# 🍷 Predicting Wine Quality with Linear Regression  
*A Reproduction of the "Bordeaux Equation" Study*

## 📖 Project Overview
This project explores whether we can **predict the quality of red Bordeaux vintages** using simple weather and age variables.  
Inspired by Orley Ashenfelter’s research on Bordeaux wines (Ashenfelter, Ashmore, Lalonde 1995), the project uses **linear regression** to model the relationship between wine prices and environmental/aging factors.

### Goals
- Can we effectively predict the quality of a vintage?
- How do the coefficients of the regression inform our understanding of wine pricing?

---

## 📊 Dataset
We use two datasets:
- **Training Data**: [wine.csv](https://users.ox.ac.uk/~mast7218/ml4business/wine.csv)  
- **Testing Data**: [wineTest.csv](https://users.ox.ac.uk/~mast7218/ml4business/wineTest.csv)  

### Columns:
- `Year` – Year grapes were harvested  
- `Price` – Average market price (proxy for wine quality)  
- `WinterRain` – Winter rainfall (mm)  
- `AGST` – Average Growing Season Temperature (°C)  
- `HarvestRain` – Harvest rainfall (mm)  
- `Age` – Age of the wine (years in cask)  

---

## ⚙️ Setup & Installation
Clone this repo and install dependencies:

```bash
git clone https://github.com/<your-username>/wine-quality-linear-regression.git
cd wine-quality-linear-regression
pip install -r requirements.txt
