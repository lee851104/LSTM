# 美股 LightGBM / Logistic 對照實驗：每組只改一個設定，看 AUC 怎麼變
$py = ".venv\Scripts\python.exe"
$common = @("-u", "run.py", "--market", "us", "--models", "logreg,lgbm", "--perm", "100")
& $py @common --horizon 5  --target abs --no-market-feats --out reports/us/e1_abs5_nomkt
& $py @common --horizon 5  --target abs                   --out reports/us/e2_abs5
& $py @common --horizon 20 --target abs                   --out reports/us/e3_abs20
& $py @common --horizon 5  --target rel --xs-rank         --out reports/us/e4_rel5_xs
& $py @common --horizon 20 --target rel --xs-rank         --out reports/us/e5_rel20_xs
& $py @common --horizon 20 --target vol                   --out reports/us/e6_vol20
