"""
LLM Safety Analyst — uses OpenAI GPT-4o to generate natural language
safety analysis and actionable recommendations from RiskReport data.

Requirements: OPENAI_API_KEY environment variable must be set.
"""

import logging
import os
from typing import Optional

from src.models import RiskReport, DensityLevel, PanicStatus, RiskLevel

logger = logging.getLogger(__name__)


def _build_prompt(reports: dict) -> str:
    """Build a structured prompt from collected RiskReport data."""
    if not reports:
        return ""

    all_reports = list(reports.values())
    max_report = max(all_reports, key=lambda r: r.risk_score)
    max_density = max(all_reports, key=lambda r: r.density.density_per_m2)
    panic_count = sum(1 for r in all_reports if r.panic.status == PanicStatus.PANIC)
    suspicious_count = sum(1 for r in all_reports if r.panic.status == PanicStatus.SUSPICIOUS)
    fall_count = sum(1 for r in all_reports if r.panic.fall_detected)
    total_frames = len(all_reports)

    prompt = f"""You are an expert crowd safety analyst. Analyse the following crowd monitoring data and provide:
1. A concise safety assessment (2-3 sentences)
2. Key risks identified (bullet points)
3. Immediate recommended actions (bullet points)
4. Long-term safety improvements (bullet points)

CROWD MONITORING DATA:
- Total frames analysed: {total_frames}
- Peak risk level: {max_report.risk_level.value.upper()} (score: {max_report.risk_score:.0%})
- Peak crowd density: {max_density.density.density_per_m2:.2f} persons/m² ({max_density.density.level.value} level)
- Maximum persons detected: {max(r.density.person_count for r in all_reports)}
- Panic behaviour frames: {panic_count}/{total_frames}
- Suspicious movement frames: {suspicious_count}/{total_frames}
- Fall detection events: {fall_count}
- Alert message: {max_report.alert_message}

Provide a professional, actionable safety report. Be specific and concise."""

    return prompt


def generate_llm_safety_analysis(reports: dict) -> Optional[str]:
    """
    Use OpenAI GPT-4o to generate a natural language safety analysis.

    Args:
        reports: Dict of camera_id -> RiskReport collected during analysis.

    Returns:
        LLM-generated safety analysis string, or None if unavailable.
    """
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        logger.warning("OPENAI_API_KEY not set — LLM analysis unavailable.")
        return None

    prompt = _build_prompt(reports)
    if not prompt:
        return None

    try:
        from openai import OpenAI  # lazy import

        client = OpenAI(api_key=api_key)
        response = client.chat.completions.create(
            model="gpt-4o",
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are an expert crowd safety analyst with experience in "
                        "large event management, stampede prevention, and emergency response. "
                        "Provide clear, actionable safety assessments."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
            max_tokens=600,
            temperature=0.3,
        )
        return response.choices[0].message.content.strip()

    except ImportError:
        logger.warning("openai package not installed. Run: pip install openai")
        return None
    except Exception as exc:
        logger.error("LLM analysis failed: %s", exc)
        return None
