import json
import os
import re
from typing import Dict, List


def _fallback_recommendation(crop: str, region: str, confidence: float) -> Dict[str, object]:
    crop_prices = {
        "rice": "INR 2,200 - 2,900 / quintal",
        "wheat": "INR 2,100 - 2,800 / quintal",
        "maize": "INR 1,900 - 2,500 / quintal",
        "cotton": "INR 6,000 - 8,200 / quintal",
        "sugarcane": "INR 300 - 420 / quintal",
        "millet": "INR 2,000 - 3,200 / quintal",
        "chickpea": "INR 5,000 - 6,800 / quintal",
        "groundnut": "INR 4,500 - 6,200 / quintal",
    }
    price = crop_prices.get(crop.lower(), "INR 2,000 - 3,500 / quintal")
    if confidence > 85:
        potential = "High"
    elif confidence > 70:
        potential = "Medium"
    else:
        potential = "Low"

    return {
        "reason": f"{crop.title()} aligns with your current soil-weather pattern and is commonly suitable for farms in {region}.",
        "market_price": price,
        "profit_potential": potential,
        "tips": [
            "Use soil-test-based fertilizer split in 2-3 doses.",
            "Maintain moisture consistency and avoid water stress at flowering stage.",
            "Scout pests weekly and apply integrated pest management early.",
        ],
    }


def _parse_json_block(text: str) -> Dict[str, object]:
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not match:
        return {}
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError:
        return {}


def get_ai_recommendation(
    crop: str,
    region: str,
    confidence: float,
    soil_data: Dict[str, float],
    weather_data: Dict[str, float],
    api_key: str | None = None,
) -> Dict[str, object]:
    key = api_key or os.getenv("GEMINI_API_KEY")
    if not key:
        return _fallback_recommendation(crop, region, confidence)

    try:
        import google.generativeai as genai

        genai.configure(api_key=key)
        model = genai.GenerativeModel("gemini-1.5-flash")

        prompt = f"""
        You are an agriculture advisor for Indian farmers.
        Input:
        - Predicted crop: {crop}
        - Region: {region}
        - Confidence: {confidence:.2f}%
        - Soil: {soil_data}
        - Weather: {weather_data}

        Return only valid JSON with keys:
        reason (string),
        market_price (string, INR range),
        profit_potential (Low/Medium/High),
        tips (array of 3 concise actionable tips).
        """
        response = model.generate_content(prompt)
        raw = response.text if hasattr(response, "text") else str(response)
        parsed = _parse_json_block(raw)
        if not parsed:
            return _fallback_recommendation(crop, region, confidence)

        tips: List[str] = parsed.get("tips", [])
        if not isinstance(tips, list) or len(tips) < 3:
            parsed["tips"] = _fallback_recommendation(crop, region, confidence)["tips"]
        return {
            "reason": parsed.get("reason", _fallback_recommendation(crop, region, confidence)["reason"]),
            "market_price": parsed.get("market_price", "INR estimate unavailable"),
            "profit_potential": parsed.get("profit_potential", "Medium"),
            "tips": parsed.get("tips", []),
        }
    except Exception:
        return _fallback_recommendation(crop, region, confidence)
