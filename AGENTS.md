# AGENTS.md

作業上の取り決め。AI エージェントも人間も同じ規則に従う。

## テストの実行

```bash
PYTHONPATH=src python -m pytest -p no:cacheprovider
```

**`-q` / `-v` を付けない。** 既定の出力には `N passed` の**件数と実行時間**が
出るので、1 回で結果が確定する。`-q` はドットだけを出して件数を落とすため、
「通ったのか」を確かめる目的でもう一度走らせることになり、同じスイートを
二度実行する無駄が生じる。

* 失敗の内訳が要るときだけ `--tb=short` を足す。件数表示は失われない。
* 特定のファイル／テストに絞るときは `-k` やパス指定を使い、`-q` は使わない。
* GPU が要るテストは `HIP_VISIBLE_DEVICES=0` を付ける（無い場合は skip）。
* テストを走らせる前に、直前の変更がテスト対象に触れているかを確認する。
  触れていないなら再実行しない。

```bash
# 例
PYTHONPATH=src python -m pytest -p no:cacheprovider
HIP_VISIBLE_DEVICES=0 PYTHONPATH=src python -m pytest tests/test_hip_gram.py -p no:cacheprovider
```

## 数値の扱い

* 参照実装 `docs/design/quant_math_reference.py` は編集しない。SHA-256 で固定
  されており、変更は仕様改訂として扱う。
* 演算順序を変える最適化は、bit 一致を主張するなら CPU 参照と同じ順序を保つ
  こと。順序が変わる場合は「一致は経験的」と明記し、既定にはしない。
* 新しい経路には、参照との一致を確かめるテストを同時に追加する。

### 浮動小数の集約は必ず `sum64` / `sum64_rows` を使う

**`Tensor.sum()`、`.mean()`、`@`、`einsum`、`cumsum` を集約に使ってはならない。**
これらは torch／BLAS の実装依存の加算順序を持ち、参照実装の昇順和と一致しない。
`docs/design/ordered_sum_v1.md` に実測と経緯がある。

| 用途 | 使うもの |
|---|---|
| 総和（スカラー） | `numeric.sum64` |
| 最終軸方向の和 `[..., K] -> [...]` | `numeric.sum64_rows` |
| 内積・行列積 | `numeric.dot64` / `mm64` / `mv64` |
| データが既に GPU 上にある | `optimizers.backends.ordered_sum_hip` |
| CPU 側の明示的な行和 | `optimizers.backends.ordered_sum_cpu` |

理由は 3 つある。どれか 1 つでも欠けると「動くが再現しない」コードになる。

1. **`torch.sum` の順序は再現できない。** `[G, 32]` の連続 `sum(dim=-1)` は
   昇順逐次和でもペアワイズ木でもストライプでも AVX-512 の水平加算でもない
   （10 候補すべて不一致）。しかもメモリ配置を変えると結果が変わる。
2. **バッチ `cumsum` も昇順和ではない。** 1 次元 `cumsum` は昇順和だが、
   バッチ次元を持つ `cumsum(-1)` も、平坦化した 1 次元 `cumsum` も違う。
   以前 `sum64` がこれを踏んでおり、1 次元入力では正しく 2 次元では静かに
   間違っていた。
3. **差は小さくても判断が変わる。** 相対 1e-13 でも、比率 1.0 と 1.25 の loss が
   2e-17 差で並ぶ場面で beta とコードが変わる。実測で参照との不一致が 12/12
   あった。

集約に見えない形も含む：`capture.py` の統計、`evaluate.py` の KLD/NLL/NMSE、
`jointq` の `d@u`・`einsum`・`h@z`、`tensor_candidates` の `@` はすべて対象。
整数の和（Top1/Top5 のヒット数、`row_changed.sum()`）は順序に依存しないので
`sum()` のままでよい。

**行の和は逐次依存なのでベクトル化しない。** `ordered_sum_kernel_cpu.cpp` は
`-fno-tree-vectorize` / `-fno-unroll-loops` / `#pragma GCC unroll 1` で
ビルドしている。`-O3` がループをアンロールすると末尾の丸めが変わる。
並列化してよいのは**行軸**だけ。
