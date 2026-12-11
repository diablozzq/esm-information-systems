"""Rebuild every result in results/ from data/, in order.

    python reproduce.py
"""

import agreement
import figures
import labels
import prisma
import validation

STEPS = [("Classification spreadsheet", labels), ("Figure 5 (PRISMA)", prisma), ("Figures 6-10", figures),
         ("Table 9 and validation", validation), ("Model agreement", agreement)]

if __name__ == "__main__":
    for title, module in STEPS:
        print(f"\n=== {title}")
        module.main()
