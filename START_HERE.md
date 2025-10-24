# RunPod Rolling Validation - START HERE

**Package Date:** October 24, 2025
**Purpose:** Validate model performance on last 1000 events using proper rolling validation

---

## What This Package Does

Tests the ensemble (4 LGBM models) on events 10587-11586 (1,000 events) using **rolling validation**:

- For each event i in [10587, 11586]:
  1. Train 4 models on events [1, i-1]
  2. Predict event i
  3. Validate against actual results
  4. Record metrics

This ensures **ZERO data leakage** and simulates real-world usage.

---

## Expected Runtime

- **Total time:** 25-30 hours
- **Per event:** ~90 seconds average
- **Breakdown:**
  - Imputation (4 methods): ~30s per event
  - Training (4 LGBM models): ~40s per event
  - Prediction + validation: ~20s per event

**IMPORTANT:** This must run overnight. Do NOT close browser or terminate pod!

---

## Quick Start Instructions

### Step 1: Upload to RunPod

1. Zip this entire folder (`runpod_rolling_validation/`)
2. Go to RunPod.io and start a **CPU pod** (GPU not needed for LGBM)
   - Recommended: 8+ vCPU, 16+ GB RAM
   - Storage: 10 GB minimum
3. Upload zip file to RunPod workspace
4. Extract: `unzip runpod_rolling_validation.zip`

### Step 2: Install Dependencies

```bash
cd runpod_rolling_validation
pip install -r requirements.txt
```

Expected time: ~2-3 minutes

### Step 3: Run Rolling Validation (Background)

```bash
# Run in background so it continues even if connection drops
nohup python rolling_validation_proper.py > rolling_validation.log 2>&1 &

# Get the process ID
echo $!
```

**Save the process ID!** You'll need it to check status later.

### Step 4: Monitor Progress

```bash
# View last 20 lines of log
tail -20 rolling_validation.log

# Watch live updates (Ctrl+C to stop watching)
tail -f rolling_validation.log

# Check progress count
grep "Processed" rolling_validation.log | tail -1

# Check if process is still running (replace PID with your process ID)
ps aux | grep rolling_validation
```

You should see output like:
```
Processed 100/1000 events...
Processed 200/1000 events...
```

### Step 5: Check Results (After Completion)

After 25-30 hours, the script will generate:

```
production/reports/rolling_validation/rolling_validation_1000_events.json
```

Download this file to your local PC.

---

## What You'll Get

The JSON file contains:

1. **Summary Statistics** (per method + ensemble):
   - Average Recall@20
   - Perfect predictions (0 wrong)
   - Good predictions (1-2 wrong)
   - Poor predictions (3+ wrong)

2. **Per-Event Results** (all 1000 events):
   - Predicted top-20
   - Actual winners
   - Wrong count
   - Recall@20 score

3. **Vote Analysis** (ensemble):
   - Strong agreement (4/4 models)
   - Moderate agreement (3/4 models)
   - Weak agreement (2/4 models)

---

## Troubleshooting

### Script Stopped Running

Check if process is alive:
```bash
ps aux | grep rolling_validation
```

If not found, check log for errors:
```bash
tail -50 rolling_validation.log
```

Restart if needed:
```bash
nohup python rolling_validation_proper.py > rolling_validation_restart.log 2>&1 &
```

### "Out of Memory" Error

Rolling validation uses ~8-12 GB RAM. If you see memory errors:
1. Terminate current pod
2. Start new pod with more RAM (32 GB recommended)
3. Re-upload and restart

### Slow Progress (>2 min per event)

This is normal for early events (more training data). Events 10587-11000 take longer than 11001-11586.

Expected per-event times:
- Event 10587: ~120s (training on 10,586 events)
- Event 11000: ~100s (training on 10,999 events)
- Event 11586: ~70s (training on 11,585 events)

### Connection Dropped

Don't worry! The `nohup` command ensures the script continues running even if you disconnect.

Just reconnect to RunPod and check progress:
```bash
tail -f rolling_validation.log
```

---

## File Structure

```
runpod_rolling_validation/
├── rolling_validation_proper.py  # Main script
├── requirements.txt               # Python dependencies
├── START_HERE.md                  # This file
├── data/
│   └── raw/
│       └── c5_Matrix.csv         # Full dataset (11,588 events)
└── src/                          # Source code
    ├── imputation/               # 4 imputation methods
    ├── modeling/                 # LGBM ranker
    ├── data_loader.py
    └── config.py
```

---

## Key Configuration

In `rolling_validation_proper.py`:

```python
START_EVENT = 10587  # First test event
END_EVENT = 11586    # Last test event (1000 total)
RETRAIN_INTERVAL = 10  # Retrain every 10 events for speed
```

**RETRAIN_INTERVAL Explanation:**
- `1`: Retrain for every single event (slowest, most accurate)
- `10`: Retrain every 10 events, reuse model in between (faster, still accurate)
- Recommended: `10` (good balance)

---

## Expected Results

Based on Phase 3 holdout testing (events 11500-11586, 87 events):
- **Best case:** ~90-100% average Recall@20
- **Realistic case:** ~70-90% average Recall@20
- **Worst case:** <70% (indicates Phase 3 was misleading)

Rolling validation will tell us the **TRUE** performance across 1000 diverse events.

---

## After Completion

1. **Download results:**
   ```bash
   # From RunPod, navigate to:
   production/reports/rolling_validation/rolling_validation_1000_events.json

   # Right-click → Download
   ```

2. **Save to local PC:**
   ```
   C:/Users/Minis/CascadeProjects/c5_new-idea/production/reports/rolling_validation/
   ```

3. **Notify dev agent** that rolling validation is complete

4. **Dev agent will:**
   - Analyze results
   - Compare to Phase 3 holdout
   - Generate comprehensive report
   - Recommend next steps

---

## Important Reminders

✓ **Use CPU pod** (not GPU) - LGBM doesn't need GPU
✓ **Run with nohup** - Keeps running if connection drops
✓ **Check progress regularly** - `tail -f rolling_validation.log`
✓ **Don't terminate pod** - Until you see "ROLLING VALIDATION COMPLETE"
✓ **Download JSON file** - This is your validation report
✓ **Budget 25-30 hours** - Let it run overnight or over weekend

---

## Support

If you encounter issues:

1. Check `rolling_validation.log` for error messages
2. Verify all dependencies installed: `pip list`
3. Check disk space: `df -h`
4. Check memory: `free -h`
5. Contact dev agent with:
   - Last 50 lines of log: `tail -50 rolling_validation.log`
   - Progress count: `grep "Processed" rolling_validation.log | tail -1`
   - Error messages (if any)

---

**Ready to Start?**

1. Upload to RunPod
2. `pip install -r requirements.txt`
3. `nohup python rolling_validation_proper.py > rolling_validation.log 2>&1 &`
4. `tail -f rolling_validation.log`
5. Wait 25-30 hours
6. Download results

**Good luck!** 🚀

---

**Last Updated:** October 24, 2025
**Package Version:** 1.0
**Contact:** Dev Agent (James)
