# usage

データの取得
```sh
python tools/get_datasets.py
```

キャリブレーション用コーパス作成
```sh
MODEL=<model_dir>
python tools/create_corpus.py \
  --model "$MODEL" \
  --calibration-tokens 128000 \
  --output datasets/corpus_128k
```
