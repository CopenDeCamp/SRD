# SRD — Seeded Residual Dither

AMD RDNA4（`gfx1201` / Wave32）向け低ビット重み量子化方式 **SRD（Seeded Residual Dither）** の量子化・評価・実験リポジトリです。

## ドキュメント

- [`docs/srd.md`](docs/srd.md) — SRD（Seeded Residual Dither）VQ 概要・ドキュメント索引
- [`docs/weight/`](docs/weight/) — 重み量子化コア仕様（[`srd_spec.md`](docs/weight/srd_spec.md)）・W4A4 拡張仕様（[`srd_w4a4_spec.md`](docs/weight/srd_w4a4_spec.md)）・量子化手順（[`srd_process.md`](docs/weight/srd_process.md)）・計測記録（[`srd_benchmark.md`](docs/weight/srd_benchmark.md)）・残作業（[`srd_todo.md`](docs/weight/srd_todo.md)）
- [`docs/kv/`](docs/kv/) — KV キャッシュ量子化仕様（[`srd_kv_spec.md`](docs/kv/srd_kv_spec.md)）・机上計測（[`srd_kv_benchmarks.md`](docs/kv/srd_kv_benchmarks.md)）・残作業（[`srd_kv_todo.md`](docs/kv/srd_kv_todo.md)）
- [`docs/miscs/`](docs/miscs/) — 実装ガイド・各種ベンチマークおよび比較レポート

## ディレクトリ構成

```text
src/srd_quark_plugin/   量子化コア・HIP/CPU カーネル・ストリーミング量子化・QAD・評価基盤
scripts/                量子化・評価・ベンチマーク実行スクリプト
tests/                  ユニットテスト・GPU 回帰テスト
docs/                   仕様書・実験レポート
research/               対照実装および実験結果
tools/                  キャリブレーション／評価コーパス作成ツール
```

## テスト

```bash
PYTHONPATH=src python -m pytest -p no:cacheprovider
```

GPU が必要なテストでは `HIP_VISIBLE_DEVICES=0` 等を指定します（未指定／GPU なし環境では自動スキップ）。

## ライセンス

本プロジェクトは [Apache License 2.0](LICENSE) の下で公開されています。
