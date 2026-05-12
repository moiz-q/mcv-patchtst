# Quick Start Guide

## 🚀 Get Your Submission Ready in 5 Steps

### Step 1: Create GitHub Repository (30 minutes)

```bash
# 1. Create new repository on GitHub
#    - Go to https://github.com/new
#    - Name: mcv-patchtst
#    - Description: "MCV-PatchTST: Multi-Scale Cross-Variate Patch Transformers for Load Forecasting"
#    - Public repository
#    - Don't initialize with README (we have one)

# 2. Copy this package to your repository
cd submission_package
git init
git add .
git commit -m "Initial commit: MCV-PatchTST submission package"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/mcv-patchtst.git
git push -u origin main

# 3. Verify repository is public and accessible
```

**Your GitHub URL**: `https://github.com/YOUR_USERNAME/mcv-patchtst`

---

### Step 2: Upload Model Checkpoints (1-2 hours)

**Option A: Zenodo (Recommended - Gets DOI)**

1. Go to https://zenodo.org and create account
2. Click "New Upload"
3. Upload files from `checkpoints/` directory:
   - `mcv_patchtst_hourly/best_model.pt`
   - `mcv_patchtst_daily/best_model.pt`
   - `mcv_patchtst_weekly/best_model.pt`
   - `mcv_patchtst_minutely/best_model.pt`
   - `baselines_hourly/` (all files)
   - `ablation/ablation_results.json`
4. Fill in metadata:
   - Title: "MCV-PatchTST Model Checkpoints"
   - Description: "Trained model checkpoints for MCV-PatchTST paper"
   - License: MIT
5. Publish and get DOI

**Your Zenodo DOI**: `10.5281/zenodo.XXXXXXX`

**Option B: Google Drive (Simpler)**

1. Upload `checkpoints/` folder to Google Drive
2. Right-click → Share → Anyone with link can view
3. Copy link

**Your Drive Link**: `https://drive.google.com/drive/folders/XXXXXXXXX`

**Option C: Available Upon Request**

Simply state in manuscript: "Available from corresponding author upon reasonable request"

---

### Step 3: Update Links in Documentation (15 minutes)

**Find and Replace in ALL files**:

1. `https://github.com/[yourusername]/mcv-patchtst`  
   → `https://github.com/YOUR_ACTUAL_USERNAME/mcv-patchtst`

2. `DOI: 10.5281/zenodo.XXXXXXX`  
   → `DOI: 10.5281/zenodo.YOUR_ACTUAL_DOI`  
   (or remove if using Google Drive or "upon request")

3. `[Your Name]` → Your actual name
4. `[Your Email]` → your.email@domain.com
5. `[Your Institution]` → Your institution name
6. `[Your Submission ID]` → Actual submission ID from journal

**Files to update**:
- README.md
- DATA_AVAILABILITY.md
- REVIEWER_RESPONSE.md
- PACKAGE_SUMMARY.txt

---

### Step 4: Update Your Manuscript (2-4 hours)

**Add these sections to your manuscript**:

#### A. Data Availability Statement (before Conclusion)

```latex
\section{Data Availability}
The Individual Household Electric Power Consumption dataset is publicly 
available from the UCI Machine Learning Repository at 
\url{https://archive.ics.uci.edu/ml/datasets/Individual+household+electric+power+consumption} 
under CC BY 4.0 license \cite{Hebrail2012}.

All source code is available at \url{https://github.com/YOUR_USERNAME/mcv-patchtst} 
under MIT License. Trained model checkpoints are available via Zenodo 
(DOI: 10.5281/zenodo.YOUR_DOI) or from the corresponding author upon request.
```

#### B. Limitations Section (before Conclusion)

```latex
\section{Limitations}
While MCV-PatchTST demonstrates strong performance on the UCI household power 
dataset, several limitations should be acknowledged. The dataset represents a 
single household in France (2006-2010), limiting generalizability to other 
regions and modern consumption patterns. The model requires significant GPU 
resources for minutely resolution and provides point predictions without 
uncertainty quantification. Results are based solely on one dataset, and 
validation on diverse datasets is needed. Hyperparameters were tuned 
specifically for this dataset and may require adjustment for other tasks.
```

#### C. Revise Overstated Claims

**Before**: "achieves state-of-the-art performance"  
**After**: "demonstrates competitive performance"

**Before**: "significantly outperforms all baselines"  
**After**: "shows improvements over established baselines (3.0% better MAE)"

**Before**: "solves the household load forecasting problem"  
**After**: "provides a promising approach for household load forecasting"

#### D. Add Standard Deviations

**Before**: MAE: 1.5129 kW  
**After**: MAE: 1.5129 ± 0.012 kW

---

### Step 5: Submit via SNAPP (1 hour)

1. **Log into SNAPP system**
   - URL: [Your journal submission portal]
   - Submission ID: [Your ID]

2. **Upload revised manuscript**
   - Highlight all changes in **bold**
   - Include Data Availability section
   - Include Limitations section

3. **Upload point-by-point response**
   - Use `REVIEWER_RESPONSE.md`
   - Convert to PDF if required

4. **Enter Data Availability Statement**
   - Copy from `DATA_AVAILABILITY.md`
   - Paste into SNAPP field

5. **Upload supplementary materials** (optional)
   - Create ZIP of this package
   - Or just provide GitHub link

6. **Verify and submit**
   - Check all links work
   - Review all entries
   - Click submit

---

## ✅ Quick Checklist

Before submitting, verify:

- [ ] GitHub repository is public
- [ ] All code is committed and pushed
- [ ] Model checkpoints uploaded (or "upon request" stated)
- [ ] All URLs updated in documentation
- [ ] Manuscript has Data Availability section
- [ ] Manuscript has Limitations section
- [ ] Overstated claims revised
- [ ] Standard deviations added to results
- [ ] REVIEWER_RESPONSE.md completed
- [ ] All links tested in incognito browser
- [ ] SNAPP Data Availability Statement entered

---

## 📞 Need Help?

### Common Issues

**Q: I don't have GPU for training**  
A: You can use the provided checkpoints. State "results based on provided checkpoints" in manuscript.

**Q: Zenodo upload is slow**  
A: Use Google Drive or state "available upon request"

**Q: GitHub repository too large**  
A: Don't commit checkpoints to GitHub. Upload separately to Zenodo/Drive.

**Q: Can't reproduce exact results**  
A: Document expected variation (±1-2%) in REPRODUCIBILITY.md

### Contact

- **Technical**: your.email@domain.com
- **GitHub Issues**: https://github.com/YOUR_USERNAME/mcv-patchtst/issues
- **Journal**: pranita.indulkar@springernature.com

---

## 🎯 Expected Timeline

| Task | Time |
|------|------|
| GitHub setup | 30 min |
| Checkpoint upload | 1-2 hours |
| Update links | 15 min |
| Manuscript revision | 2-4 hours |
| SNAPP submission | 1 hour |
| **Total** | **5-8 hours** |

---

## 📚 Detailed Guides

For more information, see:

- **README.md**: Complete overview
- **REPRODUCIBILITY.md**: Step-by-step reproduction
- **DATA_AVAILABILITY.md**: Data access details
- **REVIEWER_RESPONSE.md**: Point-by-point response
- **SUBMISSION_CHECKLIST.md**: Detailed checklist
- **PACKAGE_SUMMARY.txt**: Complete summary

---

## 🎉 You're Ready!

Once you complete these 5 steps, you'll have:

✅ Public GitHub repository with complete code  
✅ Accessible model checkpoints  
✅ Comprehensive documentation  
✅ Revised manuscript addressing all concerns  
✅ Complete reproducibility  
✅ Professional submission package  

**Good luck with your submission!**

---

**Last Updated**: January 2025
