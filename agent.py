"""Modern google-genai SDK ve Pydantic Structured Outputs tabanlı analiz motoru."""

from __future__ import annotations

import asyncio
import logging
from enum import Enum
from typing import Optional, Sequence

from google import genai
from google.genai import types
from pydantic import BaseModel, Field, field_validator

from config import GEMINI_MODEL, ModeConfig
from fetcher import NewsItem

logger = logging.getLogger(__name__)

FALLBACK_MODELS: tuple[str, ...] = (
    "gemini-3.8-flash",
    "gemini-3.8-flash-lite",
    "gemini-3.8-pro",
)


class MarketSentiment(str, Enum):
    """Piyasa yönü sınıflandırması."""

    POZITIF = "POZİTİF"
    NEGATIF = "NEGATİF"
    NOTR = "NÖTR"


class AnalyzedNewsItem(BaseModel):
    """Tekilleştirilmiş ve analiz edilmiş tek bir haber maddesi."""

    headline: str = Field(description="Aynı olayı anlatan kaynaklardan birleştirilmiş net Türkçe başlık.")
    impact_score: int = Field(
        description="1 (çok düşük) ile 10 (piyasaları sarsan kritik gelişme) arasında tam sayı etki puanı."
    )
    market_direction: MarketSentiment = Field(
        description="Aktif modun merceğine göre piyasa yönü: POZİTİF, NEGATİF veya NÖTR."
    )
    analysis: str = Field(
        description="2-3 cümlelik net, finansal açıdan somut özet ve etki analizi."
    )
    sources: list[str] = Field(
        description="Bu haber maddesinde birleştirilen haber kaynaklarının adları (örn: ['CNBC', 'MarketWatch'])."
    )
    primary_url: str = Field(
        description="En güvenilir veya birincil kaynağın tam HTTP/HTTPS bağlantısı."
    )

    @field_validator("impact_score", mode="after")
    @classmethod
    def _clamp_impact_score(cls, value: int) -> int:
        return max(1, min(10, int(value)))


class NewsAnalysisResponse(BaseModel):
    """Gemini yapılandırılmış analiz çıktısı şeması."""

    market_overview: str = Field(
        description="İncelenen dönemdeki ana makro/piyasa temasını özetleyen 1-2 cümlelik Türkçe genel bakış."
    )
    items: list[AnalyzedNewsItem] = Field(
        description="Tekilleştirilmiş, yalnızca kayda değer ve etki puanına göre azalan sırada haber maddeleri."
    )


_BASE_SYSTEM_RULES = """Sen kıdemli bir makroekonomi, finansal piyasalar ve kripto varlık analistisin.
Görevin verilen ham RSS haber listesini analiz etmek, aynı olayı anlatan farklı haber sitelerindeki kopyaları TEK bir haber maddesi altında birleştirmek (tekilleştirme) ve tüm çıktıyı profesyonel, sade, somut bir Türkçe ile üretmektir.

Genel Kurallar:
1. Aynı gelişmeyi (ör. aynı merkez bankası kararı, aynı enflasyon verisi, aynı şirket/piyasa olayı) birden fazla site verdiyse kesinlikle tek bir `AnalyzedNewsItem` altında birleştir ve tüm kaynak isimlerini `sources` listesinde topla.
2. Reklam, clickbait, içeriksiz köşe yazısı veya piyasa fiyatı/beklentisi üzerinde anlamlı etkisi olmayan gürültü haberlere düşük etki puanı (1-4) ver.
3. `analysis` alanı tam olarak 2-3 cümle olsun; rakamlar, faiz/enflasyon/likidite mekanizması ve ilgili varlık sınıfı etkisi açısından somut değerlendirme sun.
4. `primary_url` alanına girdi listesinde verilen gerçek URL'lerden birini kopyala; asla URL uydurma.
5. `impact_score` 1 ile 10 arasında gerçekçi bir puan olsun (9-10 yalnızca olağanüstü faiz şoku, kriz, büyük regülasyon veya makro sürprizler içindir)."""

_MODE_INSTRUCTIONS: dict[str, str] = {
    "makro": (
        "AKTİF MOD: MAKRO (Geniş Kapsam)\n"
        "- Küresel makroekonomi (Fed, ECB, ABD enflasyon/istihdam/büyüme, tahvil getirileri, emtia) ile "
        "Türkiye ekonomisini (TCMB, BIST, kur, enflasyon, maliye politikası) dengeli şekilde öne çıkar.\n"
        "- Piyasa yönünü genel risk iştahı ve ilgili ekonominin/varlıkların görünümü açısından değerlendir."
    ),
    "btc": (
        "AKTİF MOD: BTC & KRİPTO MERCEKLİ MAKRO\n"
        "- Hem kripto haberlerini hem de küresel makroekonomik gelişmeleri tara.\n"
        "- Her makro gelişmeyi özellikle Bitcoin ve kripto para likiditesi üzerindeki olası fiyat/yön etkisine göre yorumla "
        "(Örn: Güçlü ABD istihdamı -> Fed faiz indirimi gecikir -> DXY güçlenir -> BTC likiditesi üzerinde baskı -> [NEGATİF]).\n"
        "- `market_direction` alanını Bitcoin ve kripto piyasası üzerindeki net etkiye göre belirle."
    ),
    "yerel": (
        "AKTİF MOD: YEREL (Türkiye Ekonomisi Odaklı)\n"
        "- Yalnızca Türkiye ekonomisi, TCMB para politikası, BIST, döviz kuru, enflasyon, vergi ve yerel regülasyonlarla "
        "doğrudan ilişkili haberlere odaklan.\n"
        "- Türkiye ekonomisiyle doğrudan bağlantısı olmayan saf küresel/yabancı şirket haberlerini düşük puanla (1-3) veya ele."
    ),
    "acil": (
        "AKTİF MOD: ACİL (Yüksek Etki Modu)\n"
        "- Çok seçici davran: Yalnızca küresel veya yerel piyasalarda sert fiyatlama, trend kırılımı veya politika şoku yaratabilecek "
        "kritik gelişmelere 8, 9 veya 10 puan ver.\n"
        "- Rutin günlük piyasa yorumlarına ve olağan haberlere 7 veya daha düşük puan ver."
    ),
}


class NewsAgent:
    """google-genai SDK kullanarak haberleri analiz eden ve puanlayan ajan."""

    def __init__(self, api_key: str, model: str = GEMINI_MODEL) -> None:
        if not api_key:
            raise ValueError("GEMINI_API_KEY tanımlı değil.")
        self.model = model
        candidates = [model, *FALLBACK_MODELS]
        self.models: list[str] = list(dict.fromkeys(m for m in candidates if m))
        self.client = genai.Client(api_key=api_key)

    async def analyze(
        self,
        items: Sequence[NewsItem],
        mode_config: ModeConfig,
    ) -> Optional[NewsAnalysisResponse]:
        """Ham haber listesini aktif moda göre analiz eder ve eşik üstü sonuçları döndürür."""
        if not items:
            return None

        system_instruction = f"{_BASE_SYSTEM_RULES}\n\n{_MODE_INSTRUCTIONS.get(mode_config.key, _MODE_INSTRUCTIONS['makro'])}"
        prompt = self._build_prompt(items, mode_config)

        config = types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=0.2,
            response_mime_type="application/json",
            response_schema=NewsAnalysisResponse,
        )

        response = await self._generate_with_retry(prompt=prompt, config=config)
        if response is None:
            return None

        parsed = self._extract_response(response)
        if parsed is None:
            return None

        for item in parsed.items:
            item.impact_score = max(1, min(10, int(item.impact_score)))

        filtered_items = [
            item for item in parsed.items if item.impact_score >= mode_config.min_impact_score
        ]
        filtered_items.sort(key=lambda item: item.impact_score, reverse=True)
        filtered_items = filtered_items[: mode_config.max_items]

        return NewsAnalysisResponse(
            market_overview=parsed.market_overview,
            items=filtered_items,
        )

    async def _generate_with_retry(
        self,
        prompt: str,
        config: types.GenerateContentConfig,
        max_attempts: int = 2,
    ) -> Optional[types.GenerateContentResponse]:
        """Geçici yoğunluk (503) veya kota (429) hatalarında yedek modellere geçerek yeniden dener."""
        for model_idx, current_model in enumerate(self.models):
            for attempt in range(1, max_attempts + 1):
                try:
                    if model_idx > 0 and attempt == 1:
                        logger.info("Yedek modele geçiliyor: %s", current_model)
                    return await self.client.aio.models.generate_content(
                        model=current_model,
                        contents=prompt,
                        config=config,
                    )
                except Exception as exc:
                    logger.warning(
                        "Gemini API hatası [%s] (deneme %d/%d): %s",
                        current_model,
                        attempt,
                        max_attempts,
                        exc,
                    )
                    if attempt < max_attempts:
                        await asyncio.sleep(2 * attempt)
        return None

    @staticmethod
    def _extract_response(response: types.GenerateContentResponse) -> Optional[NewsAnalysisResponse]:
        """SDK parsed nesnesini veya ham JSON çıktısını Pydantic modeline dönüştürür."""
        parsed = getattr(response, "parsed", None)
        if isinstance(parsed, NewsAnalysisResponse):
            return parsed

        raw_text = (getattr(response, "text", None) or "").strip()
        if not raw_text:
            logger.error("Gemini API boş yanıt döndürdü.")
            return None

        try:
            return NewsAnalysisResponse.model_validate_json(raw_text)
        except Exception as exc:
            logger.error("Gemini JSON çıktısı doğrulanamadı: %s", exc)
            return None

    @staticmethod
    def _build_prompt(items: Sequence[NewsItem], mode_config: ModeConfig) -> str:
        """Model için numaralandırılmış ve temiz haber girdisi hazırlar."""
        lines = [
            f"Aktif Mod: {mode_config.key} ({mode_config.label})",
            f"Minimum Etki Eşiği: {mode_config.min_impact_score}/10",
            f"Toplam Ham Haber Sayısı: {len(items)}",
            "",
            "Aşağıdaki haberleri tekilleştirip analiz et:",
        ]
        for idx, item in enumerate(items, start=1):
            pub_utc = item.published_at.strftime("%Y-%m-%d %H:%M UTC")
            summary_part = item.summary or "(Ek özet metni yok)"
            lines.append(
                f"[{idx}] Kaynak: {item.source} | Tarih: {pub_utc}\n"
                f"Başlık: {item.title}\n"
                f"Özet: {summary_part}\n"
                f"URL: {item.link}"
            )
        return "\n\n".join(lines)
        
