# robo_gambit ♟️🤖

Autonomous chess strategy engine and computer vision pipeline designed for competitive robotics challenges.

---

## 📌 Project Overview
**robo_gambit** integrates real-time vision detection with algorithmic decision-making to analyze board states, evaluate positions, and execute optimal moves.

* **Core Pipeline:** Board state detection $\rightarrow$ Move generation $\rightarrow$ Strategic evaluation
* **Primary Task:** Fast, accurate piece and tile recognition under varying board conditions.

---

## 🧩 Current Implementations

* **`TASK1_hue` (Base Model):**
  * Custom vision model utilizing HSV/Hue-based color space segmentation.
  * Designed for robust piece localization and tile mapping.
  * Serves as the foundational baseline for downstream path planning and strategic engines.

---

## 🚀 Next Steps & Roadmap
- [ ] Refine `TASK1_hue` filtering to handle complex lighting variations.
- [ ] Integrate coordinate-mapping layer to bridge raw image output to digital chess matrices.
- [ ] Build end-to-end evaluation pipeline against standard benchmarks.
