# Submission Checklist for Scientific Reports Revision

## Pre-Submission Checklist

Use this checklist to ensure all required materials are ready before submitting your revision.

---

## ✅ Required Materials

### 1. Revised Manuscript
- [ ] Manuscript with all changes highlighted in **bold** or using track changes
- [ ] Data Availability Statement added (section before Conclusion)
- [ ] Limitations section added (section before Conclusion)
- [ ] Ethics Statement added (if required by journal)
- [ ] All overstated conclusions revised
- [ ] Standard deviations added to all main results
- [ ] Statistical significance tests included
- [ ] All figures have proper captions
- [ ] All tables have proper notes
- [ ] References properly formatted
- [ ] Word count within journal limits
- [ ] Abstract updated to reflect changes

### 2. Point-by-Point Response
- [ ] REVIEWER_RESPONSE.md completed
- [ ] All reviewer comments addressed
- [ ] All editor comments addressed
- [ ] Changes clearly explained
- [ ] Page/line numbers referenced (if applicable)
- [ ] Polite and professional tone throughout

### 3. Data Availability Statement
- [ ] Added to manuscript
- [ ] Added to SNAPP system
- [ ] UCI dataset link included
- [ ] GitHub repository link included
- [ ] Zenodo/model checkpoint link included (or "available upon request")
- [ ] License information included
- [ ] Citation information included

### 4. Supplementary Materials
- [ ] Complete source code (GitHub repository)
- [ ] README.md with installation instructions
- [ ] REPRODUCIBILITY.md with step-by-step guide
- [ ] DATA_AVAILABILITY.md with data access details
- [ ] requirements.txt with exact versions
- [ ] All configuration files included
- [ ] Example usage scripts included
- [ ] Unit tests included

### 5. Code Repository (GitHub)
- [ ] Repository created and public
- [ ] All code committed and pushed
- [ ] README.md comprehensive and clear
- [ ] LICENSE file included (MIT recommended)
- [ ] .gitignore properly configured
- [ ] Documentation complete
- [ ] Examples and tutorials included
- [ ] Issue tracker enabled
- [ ] Repository URL added to manuscript

### 6. Model Checkpoints
- [ ] Checkpoints uploaded to Zenodo or Google Drive
- [ ] DOI obtained (if using Zenodo)
- [ ] Download instructions clear
- [ ] File sizes documented
- [ ] Checksums provided (optional but recommended)
- [ ] README included with checkpoint structure
- [ ] Link added to manuscript and DATA_AVAILABILITY.md

### 7. Experimental Results
- [ ] Ablation study results (JSON) included
- [ ] Baseline comparison results (JSON) included
- [ ] Multi-resolution results (JSON) included
- [ ] Statistical significance tests (CSV) included
- [ ] Training curves (PDF/PNG) included
- [ ] All results reproducible from code

### 8. Documentation
- [ ] Installation instructions clear and tested
- [ ] Reproduction guide step-by-step
- [ ] API reference complete
- [ ] Troubleshooting section included
- [ ] FAQ section (optional but helpful)
- [ ] Contact information provided

---

## ✅ Manuscript Sections to Verify

### Abstract
- [ ] Accurately reflects revised content
- [ ] No overstated claims
- [ ] Key results with numbers
- [ ] Limitations mentioned (if space permits)

### Introduction
- [ ] Motivation clear
- [ ] Contributions clearly stated
- [ ] No overpromising

### Methods
- [ ] All methods fully described
- [ ] Reproducible from description
- [ ] Hyperparameters documented
- [ ] Data preprocessing detailed

### Results
- [ ] All results with standard deviations
- [ ] Statistical significance tests included
- [ ] Figures clear and properly labeled
- [ ] Tables properly formatted
- [ ] No cherry-picking of results

### Discussion
- [ ] Results interpreted fairly
- [ ] Limitations discussed
- [ ] Comparison with baselines fair
- [ ] Future work mentioned

### Data Availability (NEW SECTION)
- [ ] Dataset source and link
- [ ] License information
- [ ] Code repository link
- [ ] Model checkpoint availability
- [ ] Preprocessing details

### Limitations (NEW SECTION)
- [ ] Dataset limitations
- [ ] Model limitations
- [ ] Evaluation limitations
- [ ] Methodological limitations
- [ ] Honest and comprehensive

### Conclusion
- [ ] Summarizes contributions
- [ ] Acknowledges limitations
- [ ] No overstated claims
- [ ] Future work mentioned

---

## ✅ SNAPP System Entries

### Data Availability Statement
- [ ] Entered in SNAPP system
- [ ] Matches manuscript text
- [ ] All links functional
- [ ] License information included

### Competing Interests
- [ ] Declared (or "none")

### Author Contributions
- [ ] All authors listed
- [ ] Contributions specified

### Funding
- [ ] Funding sources listed (or "none")

### Acknowledgments
- [ ] Dataset providers acknowledged
- [ ] Funding agencies acknowledged
- [ ] Computing resources acknowledged

---

## ✅ Technical Verification

### Code Quality
- [ ] Code runs without errors
- [ ] All dependencies installable
- [ ] Tests pass (pytest)
- [ ] No hardcoded paths
- [ ] Proper error handling
- [ ] Code documented (docstrings)
- [ ] Style consistent (PEP 8 for Python)

### Reproducibility
- [ ] Results reproducible on your machine
- [ ] Results reproducible on different machine (if possible)
- [ ] Random seeds set for reproducibility
- [ ] Environment fully specified
- [ ] Data preprocessing deterministic
- [ ] Expected results documented with tolerances

### Documentation Quality
- [ ] No broken links
- [ ] All commands tested
- [ ] Installation instructions work
- [ ] Examples run successfully
- [ ] Troubleshooting section helpful
- [ ] Contact information correct

---

## ✅ Final Checks Before Submission

### Manuscript
- [ ] Spell check completed
- [ ] Grammar check completed
- [ ] All author names and affiliations correct
- [ ] Corresponding author email correct
- [ ] All references cited in text
- [ ] All figures and tables referenced in text
- [ ] Supplementary materials referenced in text
- [ ] Page numbers added (if required)
- [ ] Line numbers added (if required)

### Supplementary Materials
- [ ] All files named clearly
- [ ] File sizes reasonable (<100 MB per file)
- [ ] Compressed if necessary (ZIP)
- [ ] README included in ZIP
- [ ] All files virus-scanned

### Point-by-Point Response
- [ ] All comments addressed
- [ ] No comment left unanswered
- [ ] Polite and professional
- [ ] Changes clearly explained
- [ ] Formatted properly

### Repository Links
- [ ] GitHub repository public and accessible
- [ ] Zenodo DOI active (or checkpoint access method clear)
- [ ] All links tested in incognito/private browser
- [ ] Links work without authentication

### SNAPP System
- [ ] All required fields completed
- [ ] Data Availability Statement entered
- [ ] Supplementary files uploaded
- [ ] Co-authors notified
- [ ] Submission fee paid (if applicable)

---

## ✅ Post-Submission Actions

### Immediate (Within 24 hours)
- [ ] Verify submission received (check email)
- [ ] Verify all files uploaded correctly
- [ ] Notify co-authors of submission
- [ ] Save submission confirmation

### Short-term (Within 1 week)
- [ ] Monitor email for editor queries
- [ ] Respond promptly to any requests
- [ ] Keep repository updated
- [ ] Monitor repository issues/questions

### Long-term (Until acceptance)
- [ ] Maintain repository
- [ ] Keep checkpoints available
- [ ] Respond to reviewer comments promptly
- [ ] Update documentation as needed

---

## 📋 Submission Package Contents

Verify your submission package contains:

```
submission_package/
├── README.md                          ✅
├── DATA_AVAILABILITY.md               ✅
├── REPRODUCIBILITY.md                 ✅
├── REVIEWER_RESPONSE.md               ✅
├── SUBMISSION_CHECKLIST.md            ✅ (this file)
├── requirements.txt                   ✅
├── setup.py                          ✅
├── LICENSE                           ✅
│
├── mcv_patchtst/                     ✅ (complete source code)
│   ├── models/
│   ├── data/
│   ├── training/
│   ├── evaluation/
│   ├── configs/
│   └── tests/
│
├── scripts/                          ✅
│   └── download_data.py
│
├── results/                          ✅
│   └── ablation_results.json
│
└── docs/                             ✅ (optional but recommended)
    ├── ARCHITECTURE.md
    ├── API_REFERENCE.md
    └── FAQ.md
```

---

## 🚀 Ready to Submit?

If you've checked all boxes above, you're ready to submit!

### Submission Steps:

1. **Log into SNAPP system**
   - URL: [Journal submission portal]
   - Submission ID: [Your ID]

2. **Upload revised manuscript**
   - File format: PDF or Word (check journal requirements)
   - Ensure changes are highlighted

3. **Upload point-by-point response**
   - File: REVIEWER_RESPONSE.md (convert to PDF if required)

4. **Upload supplementary materials**
   - Create ZIP file of submission_package/
   - Ensure file size < 100 MB (or journal limit)
   - Include README in ZIP

5. **Enter Data Availability Statement**
   - Copy from DATA_AVAILABILITY.md
   - Paste into SNAPP system field

6. **Verify all links**
   - Test GitHub repository link
   - Test Zenodo/checkpoint link
   - Test UCI dataset link

7. **Submit**
   - Review all entries
   - Click submit button
   - Save confirmation email

---

## 📞 Need Help?

### Technical Issues
- GitHub: https://github.com/[yourusername]/mcv-patchtst/issues
- Email: your.email@domain.com

### Journal Submission Issues
- Editor: pranita.indulkar@springernature.com
- Journal support: [journal support email]

---

## 📝 Notes

### Important Reminders:
- Keep all original files backed up
- Don't delete checkpoints until paper is published
- Maintain repository even after acceptance
- Respond to community questions on GitHub
- Update documentation based on feedback

### Timeline:
- Submission deadline: [Your deadline]
- Expected review time: 2-4 weeks
- Expected revision time (if needed): 2-4 weeks
- Expected publication time: 4-8 weeks after acceptance

---

**Good luck with your submission!** 🎉

---

**Last Updated**: January 2025  
**Version**: 1.0
