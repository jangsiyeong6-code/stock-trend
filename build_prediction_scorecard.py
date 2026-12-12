"""Rebuild data/prediction_scorecard.json (all tickers, 2022+). Takes a few minutes.  python build_prediction_scorecard.py"""
import json

import prediction_eval as pe
import prediction_scorecard as ps

if __name__ == "__main__":
    result = ps.overall_scorecard(pe.predictions(None))
    ps.STORED.write_text(json.dumps(result, ensure_ascii=False, indent=1, allow_nan=False), encoding="utf-8")
    print({k: v for k, v in result.items() if k != "calibration"})
