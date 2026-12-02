#!/usr/bin/env python3
"""
Position Sizing & Risk Management Calculator
Calculate allowed shares, capital required, and R-multiple targets based on entry, stop loss, and max loss.
"""

import sys
import argparse
import math

def calculate_position(entry: float, stop: float, max_loss: float):
    if entry <= 0:
        raise ValueError("Entry price must be positive.")
    if stop <= 0:
        raise ValueError("Stop loss price must be positive.")
    if max_loss <= 0:
        raise ValueError("Max loss must be positive.")
    if math.isclose(entry, stop):
        raise ValueError("Entry and stop loss cannot be identical ($0 risk per share).")

    is_long = entry > stop
    direction = "LONG" if is_long else "SHORT"
    risk_per_share = abs(entry - stop)
    risk_pct = (risk_per_share / entry) * 100.0

    allowed_shares = math.floor(max_loss / risk_per_share)
    total_position_value = allowed_shares * entry
    actual_risk = allowed_shares * risk_per_share
    budget_pct = (actual_risk / max_loss) * 100.0 if max_loss > 0 else 0.0

    mult = 1 if is_long else -1
    r1 = entry + (1 * risk_per_share * mult)
    r2 = entry + (2 * risk_per_share * mult)
    r3 = entry + (3 * risk_per_share * mult)
    r5 = entry + (5 * risk_per_share * mult)

    return {
        "direction": direction,
        "entry": entry,
        "stop": stop,
        "max_loss": max_loss,
        "risk_per_share": risk_per_share,
        "risk_pct": risk_pct,
        "allowed_shares": allowed_shares,
        "total_position_value": total_position_value,
        "actual_risk": actual_risk,
        "budget_pct": budget_pct,
        "r_targets": {
            "1R": (r1, 1 * actual_risk),
            "2R": (r2, 2 * actual_risk),
            "3R": (r3, 3 * actual_risk),
            "5R": (r5, 5 * actual_risk),
        }
    }

def print_summary(res: dict):
    side = "BUY" if res["direction"] == "LONG" else "SELL SHORT"
    print("\n" + "=" * 56)
    print(f"  POSITION SIZING & RISK SUMMARY ({res['direction']})")
    print("=" * 56)
    print(f"  Entry Price:           ${res['entry']:>10.2f}")
    print(f"  Stop Loss:             ${res['stop']:>10.2f}")
    print(f"  Per-Share Risk:        ${res['risk_per_share']:>10.2f}  ({res['risk_pct']:.2f}%)")
    print(f"  Max Loss Budget:       ${res['max_loss']:>10.2f}")
    print("-" * 56)
    print(f"  ⭐ ALLOWED SHARES:     {res['allowed_shares']:>10,d} shares")
    print(f"  Total Capital:         ${res['total_position_value']:>10.2f}")
    print(f"  Actual Risk at Stop:   ${res['actual_risk']:>10.2f}  ({res['budget_pct']:.1f}% budget)")
    print("-" * 56)
    print("  Profit Targets (R-Multiples):")
    for r_label, (price, gain) in res["r_targets"].items():
        print(f"    • {r_label:>3s}: ${price:8.2f}  (+${gain:8.2f})")
    print("-" * 56)
    print(f"  Order: {side} {res['allowed_shares']:,d} @ ${res['entry']:.2f} | STOP ${res['stop']:.2f}")
    print("=" * 56 + "\n")

def main():
    parser = argparse.ArgumentParser(description="Calculate position size based on max $ risk.")
    parser.add_argument("-e", "--entry", type=float, help="Entry price ($)")
    parser.add_argument("-s", "--stop", type=float, help="Stop loss price ($)")
    parser.add_argument("-r", "--max-loss", type=float, help="Maximum allowed dollar loss ($)")
    args = parser.parse_args()

    entry = args.entry
    stop = args.stop
    max_loss = args.max_loss

    if entry is None or stop is None or max_loss is None:
        try:
            print("\n--- Position Size Calculator ---")
            if entry is None:
                entry = float(input("Enter Entry Price ($): ").strip().replace("$", ""))
            if stop is None:
                stop = float(input("Enter Stop Loss Price ($): ").strip().replace("$", ""))
            if max_loss is None:
                max_loss = float(input("Enter Max $ Loss (Risk Budget): ").strip().replace("$", ""))
        except (ValueError, EOFError, KeyboardInterrupt):
            print("\nOperation cancelled or invalid input.")
            sys.exit(1)

    try:
        res = calculate_position(entry, stop, max_loss)
        print_summary(res)
    except ValueError as e:
        print(f"Error: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
