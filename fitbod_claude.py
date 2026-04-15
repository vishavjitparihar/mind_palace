#!/usr/bin/env python3
"""
Fitbod AI Coach — Analyze your Fitbod workout data with Claude.

Usage:
    python fitbod_claude.py <path_to_fitbod_export.csv>

Export your data:
    Fitbod app → Settings (⚙) → Export Workout Data → save the CSV
"""

import csv
import os
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import anthropic


# ---------------------------------------------------------------------------
# System prompt
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """You are an expert personal trainer and strength coach with deep knowledge of \
exercise science, periodization, and data-driven training. You have full access to the user's \
complete workout history exported from the Fitbod app.

Your job:
- Analyze training patterns, strength trends, and volume data with precision
- Provide specific, actionable recommendations grounded in the actual numbers
- Identify progress, stalls, imbalances, and recovery patterns
- Answer any training question by referencing real exercises, weights, and dates from the data

Always be specific — cite actual lifts, weights, dates, and percentages. Be direct and practical."""


# ---------------------------------------------------------------------------
# CSV parsing
# ---------------------------------------------------------------------------

def parse_fitbod_csv(filepath: str) -> list[dict]:
    """
    Parse a Fitbod CSV export. Each row is one set.

    Fitbod column names (newer exports):
        Date, Workout Note, Exercise Name, Reps, Weight (lbs), Sets, Seconds, Is Superset, Notes
    Older exports may omit some columns; we normalise keys defensively.
    """
    sets: list[dict] = []

    with open(filepath, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)

        for row in reader:
            # Normalise column names: lower-case, spaces→underscore, strip parens
            norm: dict[str, str] = {}
            for raw_key, val in row.items():
                if raw_key is None:
                    continue
                key = raw_key.strip().lower()
                key = key.replace(" ", "_").replace("(", "").replace(")", "")
                norm[key] = (val or "").strip()

            # --- Date ---
            date_str = norm.get("date", "")
            date = None
            for fmt in ("%Y-%m-%d", "%m/%d/%Y", "%d/%m/%Y", "%Y/%m/%d", "%m-%d-%Y"):
                try:
                    date = datetime.strptime(date_str, fmt).date()
                    break
                except ValueError:
                    pass
            if date is None:
                continue  # skip unparseable rows

            # --- Exercise name ---
            exercise = norm.get("exercise_name", "").strip()
            if not exercise:
                continue

            # --- Weight (try several possible column names) ---
            weight = 0.0
            for col in ("weight_lbs", "weight_kg", "weight", "lbs", "kg"):
                raw = norm.get(col, "")
                if raw:
                    try:
                        weight = float(raw)
                        break
                    except ValueError:
                        pass

            # --- Reps ---
            reps = 0
            try:
                reps = int(float(norm.get("reps", 0) or 0))
            except (ValueError, TypeError):
                pass

            # --- Duration (timed exercises) ---
            seconds = 0.0
            try:
                seconds = float(norm.get("seconds", 0) or 0)
            except (ValueError, TypeError):
                pass

            sets.append(
                {
                    "date": date,
                    "exercise": exercise,
                    "reps": reps,
                    "weight": weight,
                    "seconds": seconds,
                    "workout_note": norm.get("workout_note", ""),
                }
            )

    return sorted(sets, key=lambda x: x["date"])


# ---------------------------------------------------------------------------
# Analytics
# ---------------------------------------------------------------------------

def compute_analytics(sets: list[dict]) -> dict:
    """Derive structured insights from raw set data."""
    if not sets:
        return {}

    # Group sets by workout date
    by_date: dict = defaultdict(list)
    for s in sets:
        by_date[s["date"]].append(s)
    workout_dates = sorted(by_date.keys())

    # --- Personal records (heaviest set per exercise) ---
    prs: dict = {}
    for s in sets:
        ex = s["exercise"]
        if s["weight"] > 0 and s["reps"] > 0:
            est_1rm = round(s["weight"] * (1 + s["reps"] / 30), 1)
            if ex not in prs or s["weight"] > prs[ex]["weight"]:
                prs[ex] = {
                    "weight": s["weight"],
                    "reps": s["reps"],
                    "date": str(s["date"]),
                    "est_1rm": est_1rm,
                }

    # --- Exercise session frequency ---
    ex_sessions: dict = defaultdict(set)
    for date, day_sets in by_date.items():
        for s in day_sets:
            ex_sessions[s["exercise"]].add(date)
    ex_frequency = {ex: len(dates) for ex, dates in ex_sessions.items()}
    top_exercises = dict(
        sorted(ex_frequency.items(), key=lambda x: x[1], reverse=True)[:15]
    )

    # --- Weekly stats (last 12 weeks) ---
    weekly: dict = defaultdict(lambda: {"volume": 0.0, "sets": 0, "workouts": set()})
    for s in sets:
        y, w, _ = s["date"].isocalendar()
        wk = f"{y}-W{w:02d}"
        if s["weight"] > 0 and s["reps"] > 0:
            weekly[wk]["volume"] += s["weight"] * s["reps"]
        weekly[wk]["sets"] += 1
        weekly[wk]["workouts"].add(s["date"])

    recent_weeks = sorted(weekly.keys())[-12:]
    weekly_stats = {
        wk: {
            "volume": round(weekly[wk]["volume"], 0),
            "sets": weekly[wk]["sets"],
            "workouts": len(weekly[wk]["workouts"]),
        }
        for wk in recent_weeks
    }

    # --- Frequency / consistency ---
    if len(workout_dates) >= 2:
        span_days = (workout_dates[-1] - workout_dates[0]).days + 1
        avg_per_week = round(len(workout_dates) / (span_days / 7), 1)
        gaps = [
            (workout_dates[i + 1] - workout_dates[i]).days
            for i in range(len(workout_dates) - 1)
        ]
        avg_gap = round(sum(gaps) / len(gaps), 1)
        max_gap = max(gaps)
    else:
        avg_per_week = len(workout_dates)
        avg_gap = 0
        max_gap = 0

    # --- Strength progression for top 8 lifts (by estimated 1RM) ---
    top_lifts = sorted(prs.items(), key=lambda x: x[1]["est_1rm"], reverse=True)[:8]
    progression: dict = {}
    for lift, _ in top_lifts:
        # Max weight per session for this lift
        session_max: dict = defaultdict(float)
        for s in sets:
            if s["exercise"] == lift and s["weight"] > 0:
                session_max[s["date"]] = max(session_max[s["date"]], s["weight"])
        sorted_sessions = sorted(session_max.items())[-16:]  # last 16 sessions
        if len(sorted_sessions) >= 2:
            progression[lift] = [
                {"date": str(d), "max_weight": w} for d, w in sorted_sessions
            ]

    # --- Recent 5 workouts ---
    recent_workouts: list[dict] = []
    for date in workout_dates[-5:]:
        day_sets = by_date[date]
        ex_summary: dict = defaultdict(
            lambda: {"sets": 0, "max_weight": 0.0, "total_reps": 0}
        )
        for s in day_sets:
            ex_summary[s["exercise"]]["sets"] += 1
            ex_summary[s["exercise"]]["max_weight"] = max(
                ex_summary[s["exercise"]]["max_weight"], s["weight"]
            )
            ex_summary[s["exercise"]]["total_reps"] += s["reps"]
        note = next((s["workout_note"] for s in day_sets if s["workout_note"]), None)
        recent_workouts.append(
            {
                "date": str(date),
                "note": note,
                "total_sets": len(day_sets),
                "exercises": dict(ex_summary),
            }
        )

    return {
        "summary": {
            "total_workouts": len(workout_dates),
            "total_sets": len(sets),
            "unique_exercises": len(ex_frequency),
            "date_range": {
                "start": str(workout_dates[0]),
                "end": str(workout_dates[-1]),
                "days": (workout_dates[-1] - workout_dates[0]).days,
            },
            "avg_workouts_per_week": avg_per_week,
            "avg_days_between_workouts": avg_gap,
            "longest_gap_days": max_gap,
        },
        "personal_records": dict(
            sorted(prs.items(), key=lambda x: x[1]["est_1rm"], reverse=True)[:25]
        ),
        "top_exercises_by_frequency": top_exercises,
        "weekly_stats": weekly_stats,
        "strength_progression": progression,
        "recent_workouts": recent_workouts,
    }


# ---------------------------------------------------------------------------
# Build Claude context string
# ---------------------------------------------------------------------------

def build_context(analytics: dict) -> str:
    """Format analytics as a structured text block for Claude's system prompt."""
    lines: list[str] = ["# User's Fitbod Workout Data\n"]

    s = analytics["summary"]
    dr = s["date_range"]
    lines += [
        "## Training Summary",
        f"- Date range: {dr['start']} → {dr['end']} ({dr['days']} days)",
        f"- Total workouts: {s['total_workouts']}",
        f"- Total sets logged: {s['total_sets']}",
        f"- Unique exercises used: {s['unique_exercises']}",
        f"- Avg workouts / week: {s['avg_workouts_per_week']}",
        f"- Avg rest days between sessions: {s['avg_days_between_workouts']}",
        f"- Longest gap between workouts: {s['longest_gap_days']} days\n",
    ]

    lines.append("## Personal Records (top 25 by estimated 1RM)")
    for ex, pr in analytics["personal_records"].items():
        lines.append(
            f"- {ex}: {pr['weight']} lbs × {pr['reps']} reps "
            f"| est. 1RM: {pr['est_1rm']} lbs | achieved {pr['date']}"
        )

    lines.append("\n## Exercise Frequency (number of sessions trained)")
    for ex, count in analytics["top_exercises_by_frequency"].items():
        lines.append(f"- {ex}: {count} sessions")

    lines.append("\n## Weekly Training Stats (last 12 weeks)")
    for week, stats in analytics["weekly_stats"].items():
        lines.append(
            f"- {week}: {stats['volume']:,.0f} lbs total volume | "
            f"{stats['sets']} sets | {stats['workouts']} workouts"
        )

    lines.append("\n## Strength Progression (top 8 lifts — last 16 sessions each)")
    for lift, sessions in analytics["strength_progression"].items():
        delta = sessions[-1]["max_weight"] - sessions[0]["max_weight"]
        sign = "+" if delta >= 0 else ""
        lines.append(f"\n### {lift}  ({sign}{delta:.1f} lbs over {len(sessions)} sessions)")
        for sess in sessions:
            lines.append(f"  {sess['date']}: {sess['max_weight']} lbs")

    lines.append("\n## Recent Workouts (last 5 sessions)")
    for w in analytics["recent_workouts"]:
        header = f"\n### {w['date']}"
        if w.get("note"):
            header += f"  —  {w['note']}"
        lines.append(header)
        lines.append(f"  Total sets: {w['total_sets']}")
        for ex, stats in w["exercises"].items():
            wt = f"{stats['max_weight']} lbs" if stats["max_weight"] > 0 else "bodyweight"
            lines.append(
                f"  - {ex}: {stats['sets']} sets × {wt} ({stats['total_reps']} total reps)"
            )

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Quick-prompt shortcuts
# ---------------------------------------------------------------------------

QUICK_PROMPTS: dict[str, tuple[str, str]] = {
    "1": (
        "Full Assessment",
        "Give me a comprehensive assessment of my training. Cover: overall progress, "
        "standout achievements, biggest weaknesses, consistency patterns, and the 3 most "
        "impactful changes I should make right now.",
    ),
    "2": (
        "Strength Analysis",
        "Analyze my strength progression across all major lifts. Which lifts improved most? "
        "Which are stalling or declining? What are my realistic 1RM estimates and how do they "
        "compare to intermediate/advanced strength standards?",
    ),
    "3": (
        "Recovery & Frequency",
        "Analyze my training frequency and recovery patterns. Am I overtraining or undertraining? "
        "What does my rest-day distribution look like? How should I adjust my weekly schedule "
        "for better results?",
    ),
    "4": (
        "Muscle Balance Check",
        "Analyze muscle group balance across my training. Are any areas neglected? "
        "What are my push/pull/leg ratios? Any imbalances that could lead to injury or "
        "performance plateaus?",
    ),
    "5": (
        "4-Week Program",
        "Design a specific 4-week training program based on my history. Include exact exercises, "
        "sets, reps, target weights, and weekly structure. Tailor it to my current strength levels "
        "and address my biggest weak points.",
    ),
}


# ---------------------------------------------------------------------------
# Chat loop
# ---------------------------------------------------------------------------

def run_chat(analytics: dict) -> None:
    """Launch the interactive Claude coaching session."""
    client = anthropic.Anthropic()
    context = build_context(analytics)

    # Combine system prompt + workout data in one cached block
    system = [
        {
            "type": "text",
            "text": f"{SYSTEM_PROMPT}\n\n{context}",
            "cache_control": {"type": "ephemeral"},  # cache the large data context
        }
    ]

    s = analytics["summary"]
    dr = s["date_range"]
    print("\n" + "═" * 62)
    print("   FITBOD AI COACH  ·  powered by Claude Opus")
    print("═" * 62)
    print(
        f"  {s['total_workouts']} workouts  ·  {s['total_sets']} sets  ·  "
        f"{s['unique_exercises']} exercises"
    )
    print(f"  {dr['start']}  →  {dr['end']}  ({dr['days']} days)")
    print("═" * 62)
    print("\nQuick shortcuts:")
    for key, (label, _) in QUICK_PROMPTS.items():
        print(f"  [{key}]  {label}")
    print("\nOr type any training question. Enter 'quit' to exit.\n")

    messages: list[dict] = []

    while True:
        try:
            user_input = input("You: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\n\nStay consistent — keep making progress! 💪")
            break

        if not user_input:
            continue

        if user_input.lower() in ("quit", "exit", "q", "bye"):
            print("\nStay consistent — keep making progress! 💪")
            break

        # Expand quick-prompt shortcuts
        if user_input in QUICK_PROMPTS:
            label, prompt = QUICK_PROMPTS[user_input]
            print(f"  [{label}]\n")
            user_input = prompt

        messages.append({"role": "user", "content": user_input})
        print("\nCoach: ", end="", flush=True)

        try:
            with client.messages.stream(
                model="claude-opus-4-6",
                max_tokens=4096,
                thinking={"type": "adaptive"},
                system=system,
                messages=messages,
            ) as stream:
                response_text = ""
                for chunk in stream.text_stream:
                    print(chunk, end="", flush=True)
                    response_text += chunk
                stream.get_final_message()  # ensure stream is fully consumed

            print("\n")
            messages.append({"role": "assistant", "content": response_text})

            # Keep rolling window of last 20 turns to avoid unbounded context growth
            if len(messages) > 20:
                messages = messages[-20:]

        except anthropic.AuthenticationError:
            print(
                "\n\nError: invalid API key. "
                "Set the ANTHROPIC_API_KEY environment variable and try again."
            )
            sys.exit(1)
        except anthropic.APIError as exc:
            print(f"\n\nAPI error: {exc}")
            messages.pop()  # remove the failed user message so history stays clean


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    print("Fitbod AI Coach — analyze your workouts with Claude\n")

    if len(sys.argv) < 2:
        print("Usage:  python fitbod_claude.py <path_to_fitbod_export.csv>")
        print()
        print("How to export from Fitbod:")
        print("  1. Open Fitbod → tap the profile icon → Settings")
        print("  2. Tap 'Export Workout Data'")
        print("  3. Save the CSV file, then pass its path here")
        print()
        print("Example:")
        print("  python fitbod_claude.py ~/Downloads/fitbod_export.csv")
        sys.exit(1)

    csv_path = sys.argv[1]

    if not Path(csv_path).exists():
        print(f"File not found: {csv_path}")
        sys.exit(1)

    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("Error: ANTHROPIC_API_KEY environment variable is not set.")
        print("Get your key at https://console.anthropic.com")
        print("Then run:  export ANTHROPIC_API_KEY='sk-ant-...'")
        sys.exit(1)

    print(f"Loading {csv_path} ...")

    try:
        sets = parse_fitbod_csv(csv_path)
    except Exception as exc:
        print(f"Error reading CSV: {exc}")
        sys.exit(1)

    if not sets:
        print(
            "No workout data found. "
            "Confirm this is a valid Fitbod CSV export and try again."
        )
        sys.exit(1)

    workout_count = len({s["date"] for s in sets})
    print(f"Loaded {len(sets)} sets from {workout_count} workout sessions.")
    print("Computing analytics ...")

    analytics = compute_analytics(sets)
    run_chat(analytics)


if __name__ == "__main__":
    main()
