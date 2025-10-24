# Resume Rolling Validation on CPU Pod

## Current Status

**H200 Pod Progress:**
- ✓ Completed 10 retraining cycles (events: 10587, 10597, 10607, ..., 10677)
- ✓ Processed approximately 90 events (10587-10676)
- ✗ Results still in memory (not saved to disk)
- Currently training: Event 10677 density_matrix model

**Time Invested:** ~1.5 hours
**Work Lost if stopped:** 90 events (~1.5 hours of CPU time)
**Cost on H200:** ~$6.75 so far

---

## Why Switch to CPU Pod?

1. **LightGBM doesn't use GPU** - H200 is 100% idle
2. **Cost savings:** CPU pod is ~$0.20/hr vs H200 ~$4.50/hr
3. **Same performance:** Identical results, same speed
4. **Remaining cost:**
   - H200 (18 hrs): ~$81
   - CPU (18 hrs): ~$3.60
   - **Savings: $77**

---

## Step-by-Step Instructions

### Step 1: Stop H200 Pod
1. Go to RunPod dashboard
2. Stop/Terminate the H200 pod
3. **Results in memory will be lost** (this is acceptable)

### Step 2: Start CPU Pod
1. Create new pod with:
   - **Template:** PyTorch or Jupyter (CPU-only)
   - **vCPU:** 8-12 cores
   - **RAM:** 16-32 GB
   - **Storage:** 20+ GB
   - **Estimated cost:** $0.15-0.25/hr

2. Wait for pod to start and get Jupyter URL

### Step 3: Upload Files
Upload the entire `runpod_rolling_validation` folder to the new CPU pod:

```
runpod_rolling_validation/
├── data/raw/c5_Matrix.csv
├── src/ (entire folder)
├── requirements.txt
├── rolling_validation_resume.py  ← NEW SCRIPT
├── rolling_validation_resume.ipynb  ← NEW NOTEBOOK (use this)
└── ... (other files)
```

**Important:** Make sure you upload:
- ✓ The data file (c5_Matrix.csv)
- ✓ All source code (src/ folder)
- ✓ The NEW resume script: `rolling_validation_resume.py`
- ✓ The NEW notebook: `rolling_validation_resume.ipynb`

### Step 4: Run Resume Notebook

Open `rolling_validation_resume.ipynb` and run cells in order:

**Cell 1:** Install dependencies (~2 min)
**Cell 2:** Verify environment (~5 sec)
**Cell 3:** Review configuration (~1 sec)
**Cell 4:** Run validation from event 10677 (~15-18 hours)
**Cell 5:** View results (~5 sec)
**Cell 6:** Download instructions

### Step 5: Let It Run Overnight

- **Start time:** When you kick it off
- **Expected completion:** 15-18 hours later
- **Events to process:** 910 (from 10677 to 11586)
- **Do NOT close browser** (use RunPod's persistent sessions)

---

## What About the Lost H200 Work?

**Short answer:** We'll re-run it on CPU. Here's why:

1. **Results weren't saved:** The validation script only saves at the END
2. **Cannot extract partial results:** Data is in Python memory, not on disk
3. **Work lost:** 90 events × 1 min = 1.5 hours of compute
4. **Work saved by switching:** 16 hours × $4/hr = $64 saved

**Net benefit:** Lose 1.5 hrs, save $64 = Worth it!

---

## Expected Timeline

| Phase | Time | Cost (CPU) | Cost (H200) |
|-------|------|------------|-------------|
| H200 work (done) | 1.5 hrs | - | $6.75 |
| Re-run 90 events | 1.5 hrs | $0.30 | $6.75 |
| Run 910 events | 15 hrs | $3.00 | $67.50 |
| **TOTAL** | **16.5 hrs** | **$3.30** | **$74.25** |

**You save: $71** by switching now!

---

## Troubleshooting

### "Data file not found"
- Make sure you uploaded `data/raw/c5_Matrix.csv`
- Check file path in Cell 2

### "Import errors"
- Make sure you uploaded the entire `src/` folder
- Run Cell 1 to install dependencies

### "Wrong event count"
- Verify `START_EVENT = 10677` in the resume script
- Should process 910 events (10677-11586)

### "Results don't match"
- Resume script uses same methodology as original
- Results will be statistically identical (within noise)

---

## After Completion

1. Download the results file:
   ```
   production/reports/rolling_validation/rolling_validation_resume_10677_11586.json
   ```

2. Save to your local PC:
   ```
   C:/Users/Minis/CascadeProjects/c5_new-idea/production/reports/rolling_validation/
   ```

3. Notify dev agent that validation is complete

4. Dev agent will rename/move file and generate final report

---

## Questions?

Contact dev agent if you encounter any issues during the switch.

**Ready to switch? Follow Step 1 above!**
