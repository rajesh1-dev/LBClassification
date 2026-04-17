"""
LLM Classification Module
Simple functions to classify real estate brokers via GPT-4o-mini or Gemini 1.5 Flash.

Usage:
    pip install openai google-genai

    from llm import classify_openai, classify_gemini

    result = classify_openai("about_us_text", "serper_snippet")
    result = classify_gemini("about_us_text", "serper_snippet")
"""

import json
import os


def load_system_prompt(filepath: str = "system_prompt.txt") -> str:
    """Load system prompt from file."""
    with open(filepath, "r") as f:
        return f.read().strip()


def build_user_prompt(about_text: str, snippet: str) -> str:
    """Build user prompt from about us text and search snippet."""
    parts = []

    if snippet:
        parts.append(f"Google Search Snippet:\n{snippet}")

    if about_text:
        parts.append(f"Website About Us Page:\n{about_text}")

    if not parts:
        return "No information available."

    return "\n\n".join(parts)


def _openai_usage(response) -> dict:
    """Extract token counts from OpenAI chat completion response."""
    u = getattr(response, "usage", None)
    if not u:
        return {}
    return {
        "llm_input_tokens": getattr(u, "prompt_tokens", None),
        "llm_output_tokens": getattr(u, "completion_tokens", None),
        "llm_total_tokens": getattr(u, "total_tokens", None),
    }


def _gemini_usage(response) -> dict:
    """Extract token counts from google-genai generate_content response."""
    um = getattr(response, "usage_metadata", None)
    if not um:
        return {}
    inp = getattr(um, "prompt_token_count", None)
    out = getattr(um, "candidates_token_count", None)
    tot = getattr(um, "total_token_count", None)
    if tot is None and inp is not None and out is not None:
        tot = inp + out
    return {
        "llm_input_tokens": inp,
        "llm_output_tokens": out,
        "llm_total_tokens": tot,
    }


def parse_response(text: str) -> dict:
    """Parse LLM response into a classification dict."""
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.split("\n", 1)[-1]
        cleaned = cleaned.rsplit("```", 1)[0]
    cleaned = cleaned.strip()

    try:
        data = json.loads(cleaned)
        return {
            "classification": data.get("classification", "Unknown"),
            "confidence": data.get("confidence", 0),
            "reasoning": data.get("reasoning", ""),
        }
    except json.JSONDecodeError:
        return {
            "classification": "Error",
            "confidence": 0,
            "reasoning": f"Failed to parse: {text[:200]}",
        }


def classify_openai(about_text: str, snippet: str,
                     prompt_file: str = "system_prompt.txt") -> dict:
    """Classify using GPT-4o-mini."""
    from openai import OpenAI

    system_prompt = load_system_prompt(prompt_file)
    user_prompt = build_user_prompt(about_text, snippet)
    print("Calling OpenAI API \n")

    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not set (required for classify_openai).")

    client = OpenAI(api_key=api_key)
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.1,
        max_tokens=300,
    )
    content = response.choices[0].message.content
    result = parse_response(content if content is not None else "")
    result.update(_openai_usage(response))
    return result


def classify_gemini(about_text: str, snippet: str,
                    prompt_file: str = "system_prompt.txt") -> dict:
    """Classify using Gemini via the google-genai SDK (replaces deprecated google-generativeai)."""
    from google import genai
    from google.genai import types

    print("about_text = " + about_text)
    print("snippet = " + snippet)

    system_prompt = load_system_prompt(prompt_file)
    user_prompt = build_user_prompt(about_text, snippet)

    print("user_prompt = \n" + user_prompt)

    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not set (required for classify_gemini).")

    model_id = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")
    client = genai.Client(api_key=api_key)
    response = client.models.generate_content(
        model=model_id,
        contents=user_prompt,
        config=types.GenerateContentConfig(
            system_instruction=system_prompt,
            temperature=0.1,
            max_output_tokens=300,
        ),
    )
    text = (response.text or "").strip()
    print("text = " + text)
    if not text:
        parts = getattr(response, "parts", None)
        if parts:
            text = "".join(getattr(p, "text", "") for p in parts if hasattr(p, "text"))
    result = parse_response(text)
    result.update(_gemini_usage(response))
    return result


# --- Quick test ---
if __name__ == "__main__":
    snippet = "HomeSmart is a full-service real estate brokerage helping buyers and sellers find their dream homes across the US."
    about_text = "Welcome to HomeSmart. Search homes for sale, connect with a local real estate agent, and explore neighborhoods. Whether you are buying your first home or selling, our agents guide you every step of the way."

    if os.environ.get("OPENAI_API_KEY"):
        print("Testing GPT-4o-mini...")
        result = classify_openai(about_text, snippet)
        print(json.dumps(result, indent=2))

    if os.environ.get("GEMINI_API_KEY"):
        print("\nTesting Gemini 1.5 Flash...")
        result = classify_gemini(about_text, snippet)
        print(json.dumps(result, indent=2))