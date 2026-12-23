# CPZ BASIC 音声機能（TALK／LISTEN）— chibi TTS・ASR の移植

M5Stack **CardputerZero**（SoC は Raspberry Pi CM0）向けベアメタル
BASIC **CPZ BASIC** の音声2コマンド、音声合成 **TALK**
（stage 31 から継続）と音声認識 **LISTEN**（stage 32 で追加）は、
音声エンジン **chibi シリーズ**（TTS: chibi-tts、読み推定:
chibi-yomi、ASR: chibi-asr）を、ESP32-S3 / FreeRTOS 向けパッケージ
（chibi-asr-tts-esp32）から **Circle（ベアメタル AArch64）へ移植**して
組み込んだものです。この文書では使い方・使用例と、移植の構成・
変更点・モデルファイル・エラーと注意点をまとめます。
コマンドの書式詳細は `docs/CPZ-BASIC命令表.txt` を参照してください。

> **この README は音声機能の解説です。** プロジェクト全体の概要、
> ビルド手順、microSD への書き込み、ライセンスの一覧表、謝辞は
> **[README-CPZ-BASIC.md](README-CPZ-BASIC.md)** を参照してください。

> **状態（stage 32）**：コマンドの表面（TALK）は stage 31 の
> Koyori-TTS Nano 構成で実機確認済みですが、**chibi エンジンへの
> 差し替えと LISTEN は実機未確認です**。確認が取れ次第
> README-CPZ-BASIC.md を更新します。マイク入力経路
> （I2S RX ＋ ES8388 ADC）は本移植での新規実装です。

## 1. コマンド早見

| コマンド | 機能 |
|---|---|
| `TALK "KONNICHIWA"` | ローマ字または半角カナで指定した文を発声（全角カナ不可） |
| `TALK` | 引数なし：直前の発話を繰り返す（LISTEN の認識結果も含む） |
| `TALK 1`〜`TALK 7` | 内蔵サンプル7種を発声 |
| `TALK 0` / `LISTEN 0` | エンジン・声のクレジットを画面表示 |
| `LISTEN 5` | 本体マイクから5秒録音して認識（1〜60秒、省略時5秒） |
| `LISTEN 5:TALK` | 認識結果をそのまま読み上げる（オウム返し） |

共通の性質:

- 両コマンドとも**処理が完了するまで BASIC は停止**します。
  ESC で中断できます（プログラム実行中はプログラムも停止）
- セッション中最初の TALK／LISTEN 呼び出し時に microSD から
  モデル（約 14.5 MB）を読み込むため**数秒かかります**
  （`CHIBI: loading models...` と表示。2回目以降は即時）
- 音量は PLAY の MML `V`（V0〜V15、初期値10）に追従します
- すべてオフラインで動作します（ネットワーク不要、録音ファイルは
  作りません）

## 2. 使用例

### 2.1 TALK の基本

```basic
TALK "KONNICHIWA"
```

文字列は**ローマ字または半角カナ**で指定します（全角カナは
受け付けません）。長音は「O」を重ねて `OHAAYOO` のように書きます。

```basic
TALK "OHAAYOO GOZAIMASU"
TALK "ｺﾝﾆﾁﾊ"
```

半角カナは内蔵キーボードの sym 層（キートップ青字）や USB
キーボードから入力できます。

### 2.2 内蔵サンプルと繰り返し

| 指定 | 発声 |
|---|---|
| `TALK 1` | KONNICHIWA |
| `TALK 2` | ICHIJAM |
| `TALK 3` | OHAAYOO GOZAIMASU |
| `TALK 4` | GENKI DESUKA |
| `TALK 5` | ARIGATOO GOZAIMASU |
| `TALK 6` | SAYOONARA |
| `TALK 7` | OTSUKARESAMA DESITA |

引数なしの `TALK` は**直前の発話を繰り返します**（文字列発話・
サンプル・LISTEN の認識結果のいずれか）。

```basic
TALK "SAYOONARA"
TALK            ' 「サヨーナラ」をもう一度
```

### 2.3 音量を変える

```basic
PLAY "V15"
TALK "KYOHA II TENKI DESUNE"
```

音量は MML の `V`（V0〜V15）に追従します（初期値10）。
PLAY の `@`（楽器）は TALK には効きません（声は「あいろぐ」固定）。
発話開始時に PLAY／BEEP の音は止まります。

### 2.4 長文は自動分割

```basic
TALK "KYOHA II TENKI DESUNE. ASOKO DE PAKUN WO SHIMASHOO."
```

句点・読点・！？、および 30 文字ごとに文へ分割して読み上げます
（chibi-yomi は1文32文字まで。文の間に 0.1 秒の無音を挿入）。
変換後 1024 バイトまで指定できます。発話中に ESC を押すと
その場で止まります。

### 2.5 LISTEN で話しかける

```basic
LISTEN 5
```

本体マイクから 5 秒録音し、認識します。録音中は毎秒1個の「.」を
表示します。結果は次のように扱われます:

1. **認識文（漢字かな交じり）を画面に表示**
2. **半角カナに変換したテキストをキー入力バッファへ流し込む**
   — 次の INPUT やコマンド入力に、キーボードから打ったのと同じように
   貼り付きます
3. **直前の発話としても登録**する — 直後の引数なし TALK で読み上げられます

つまりオウム返しは1行で書けます:

```basic
LISTEN 5:TALK
```

録音秒数は 1〜60 で指定できます（`LISTEN 30` で30秒）。ESC で
打ち切ると、打ち切った時点までの音声で認識を試みます
（プログラム実行中は ESC で停止）。0.25 秒未満や無音のみでは
`LISTEN ERR` を表示して何も貼り付きません。

### 2.6 INPUT と組み合わせる

LISTEN が流し込むテキストはキー入力バッファに入るので、
続く INPUT で読めます（**Enter は含まれない**ので、確定は
自分で押します）。

```basic
10 ' LISTEN → INPUT → TALK
20 CLS
30 PRINT "ONAMAE WO ITTE KUDASAI"
40 LISTEN 5
50 INPUT A$
60 PRINT "HELLO,";A$
70 TALK "HELLO ";A$
```

- A$ に入るのは半角カナの認識結果です（濁点・半濁点は直後の
  ﾞ/ﾟ に分離、句読点は「。」に置き換え、漢字・英字は落ちます）
- 認識に失敗した場合は何も貼り付かないので、INPUT は空のまま
  先へ進みます

### 2.7 おうむ返しのループ

```basic
10 ' おうむ返し
20 LISTEN 5:TALK
30 GOTO 20
```

ESC で止めるまで、話しかけた内容をそのまま読み上げ続けます。

### 2.8 クレジット表示

```basic
TALK 0
LISTEN 0
```

どちらもエンジン（chibi シリーズ、ESP32-S3 ポート、Corvelis
パッケージ）と声（「あいろぐ」）のクレジットを画面表示します。
生成音声を公開物に使う場合の表示義務については
[README-CPZ-BASIC.md](README-CPZ-BASIC.md) の「ライセンス」の節を
参照してください。

## 3. 移植元とクレジット

| 要素 | 出典 | ライセンス |
|---|---|---|
| chibi シリーズ（chibi-asr / chibi-tts / chibi-yomi） | 逆瀬川（Sakasegawa）さん | Apache-2.0 |
| ESP32-S3 ASR ポート | nnn112358 さん（https://github.com/nnn112358/Chibi-ASR_for_M5CoreP4X ） | Apache-2.0 |
| パッケージング（boards/s3 構成、`tools/prepare.py`） | Corvelis さん（https://github.com/Corvelis/chibi-asr-tts-esp32 ） | Apache-2.0 |
| 音声モデル（ASR・読み推定） | https://huggingface.co/simulacra-inc/chibi-asr 、chibi-yomi | Apache-2.0 系 |
| 音声モデル（TTS、声「あいろぐ」） | https://huggingface.co/AILogDev/chibi-tts-ailog | Apache-2.0 系 |
| ローマ字・半角カナ変換器 | TalkJam（tomos2027 さん、https://github.com/tomos2027/TalkJam ）から取り込み | MIT |

本移植ではエンジンを **固定リビジョン**
`Corvelis/chibi-asr-tts-esp32` commit
`db6760ec1a833b94bf6e16b1458b0598e1ca2a16` に合わせており、
移植側の改変（`CHIBI_CIRCLE` 分岐、SD ロード、単一コード逐次化）は
各ファイル冒頭の SPDX / 著作権表示とともに
`cardputerzero-basic/chibi/` 内に保持しています。

## 4. 音声モデル

TALK と LISTEN は同一のエンジン・モデルセットを使い、
**セッション中最初の TALK／LISTEN 呼び出し時に** microSD の
`CPZB/` フォルダから RAM へ一括読み込みします（12.9 MB の読み込みで
数秒。2回目以降は載っているモデルを再利用します）。

| ファイル | サイズ | 内容 |
|---|---|---|
| `CPZB/CHIBI_TRIO.BIN` | 12,937,152 バイト | chibi-asr と chibi-yomi の重み（rANS 圧縮ページ、連続 RAM ブロックにロード） |
| `CPZB/CHIBI_TTS.BIN` | 1,214,581 バイト | chibi-tts の重み（rANS 圧縮。発話時に共有 Scratch へ展開） |
| `CPZB/CHIBI_DECODER.BIN` | 375,104 バイト | 合成の蒸留デコーダ（`chibi_decoder[]` へコピー） |

### モデルの中身

- **TRIO** は rANS 圧縮ページの集合で、`chibi/work/asr_data.h` の
  `asrPages[]` / `yomiPages[]` のオフセット表に沿って
  **層（ページ）ごとに展開**しながら使います（ASR 用と Yomi 用の
  ページグループを1ファイルにまとめてあります）
- **TTS** はページ単位で発話時に共有 Scratch（約 4.3 MB）へ
  遅延展開します（発話の最初の1文で展開、以後は再利用）
- **DECODER** は `decoder.inc` が定義する静的バッファ
  `chibi_decoder[]` へ起動時にコピーします（375,104 バイト固定）
- 声の設定は `chibi/work/voice.h`（`CHIBI_VOICE`「あいろぐ」、
  `CHIBI_DISTILL 1`＝蒸留デコーダ使用）

### モデルの生成

`./fetch_chibi_models.sh` が上記リポジトリを固定コミットで clone し、
`tools/prepare.py` を実行して `chibi-models/` へ3ファイルを配置します
（入力モデルはリビジョン固定・SHA-256 検証付き。Python 3.10〜3.12、
numpy、curl、C++17 コンパイラが必要で、初回は Hugging Face から
約 25 MB 取得します）。生成物をカードの `CPZB/` へ
**大文字のファイル名のまま**コピーしてください。

### CRC 検証

`CHIBI_TRIO.BIN` はロード時に zlib 互換 CRC32 で検証し、期待値は
`cardputerzero-basic/chibi/work/asr_data.h` の `asrSize` / `asrCRC`
にコンパイル込みされています（TTS と DECODER は読み込みサイズで
検査します）。**別リビジョンでモデルを作り直した場合はこのヘッダの
更新も必要です**（固定リビジョンからの生成なら決定的なので通常は
不要です）。不一致時はエラー表示で TALK/LISTEN は実行されません。

## 5. 移植の設計（ESP32-S3 版からの変更点）

エンジン本体のグラフ・重みは上流のままで、プラットフォーム結合部を
Circle / ベアメタル向けに置き換えています。ビルドフラグは
`-DCHIBI_CIRCLE -DCHIBI_MAPPED -DCHIBI_YOMI`
（chibi オブジェクトのみ `-O3 -ffast-math -fno-math-errno`、
S3 ビルドに合わせた浮動小数点フラグ。参照実装カーネルは素の C++ で、
ESP32-S3 の P4 PIE アセンブリは不使用）。

| 項目 | ESP32-S3 版 | 本移植 |
|---|---|---|
| 実行環境 | ESP-IDF ＋ FreeRTOS | Circle ベアメタル（Pi CM0 / AArch64） |
| 並列化 | 2コア（タスク並列） | 単一コード逐次（`set_num_threads(1)`。グラフは同一） |
| モデル配置 | flash の mmap | SD から RAM へ一括ロード（CRC32 検証）。`CHIBI_MAPPED` で連続ブロックとして扱う |
| エラー処理 | `std::runtime_error` を throw | Circle は `-fno-exceptions` のため `streamed::failed` フラグで報告（`stream_weights.h` の CHIBI_CIRCLE 分岐） |
| 時間取得 | esp_timer | `chibi_time_us()` → `plat_time_us()` |
| 長時間処理中の待機 | `vTaskDelay(1)` | `chibi_yield()` → BASIC サービスのポンプ（ESC 確認・キー処理）。エンコーダ層・クリップ単位で呼ぶ |
| libc | newlib / ESP-IDF | リンクに必要な最小スタブ（`strtol` / `strtof` は設定値読み用の簡易実装、`printf` / `puts` は無音化） |
| 音声入出力 | ESP 側 I2S | I2S ＋ ES8388 コーデック（`kernel.cpp`、本移植の新規実装） |
| テキスト前処理 | デモ内蔵 | TalkJam 由来のローマ字・半角カナ変換 ＋ 文分割（`talk.cpp`） |

### RAM 予算（Pi CM0 は 512 MB）

- モデル3点で約 14.5 MB
- エンジン共有 Scratch 約 4.3 MB（60 秒取り込みリング、ASR の
  2 MB ワークスペース＝Yomi と共有、TTS の音声・グラフバッファ）
- `listen.cpp` の録音バッファは最大 60 秒（1.92 MB、静的 BSS）で
  **エンジンのメモリとは別**に確保してあるため、LISTEN と TALK が
  エンジンメモリ上で衝突しません（エンジン内蔵の取り込みリングは
  使用しない）
- `kernel.cpp` のマイクリングは 75 秒分 @ 16 kHz

### stage 31 → 32 の差分（BASIC コア側）

- トークン `LISTEN`（code 138）を追加、`N_TOKEN` を 135 に拡張
  （`LCD` 136、`TALK` 137 に続く追加。既存トークンのコードは不変）。
  `LISTEN` は文字列引数を受け付けません（指定されても省略時と同じ
  扱いにします）
- Makefile: stage 31 までの Koyori-TTS Nano エンジン
  （`koyori.o` / `KoyoriVoice.o` / `reading.o`）をビルドから外し、
  `listen.o`、`chibi_bridge.o` と chibi のオブジェクト12個を追加。
  `koyori/talk_text.o`（TalkJam 由来の変換器）は継続使用。
  `koyori/` フォルダとライセンス文書は stage 31 の記録として残して
  あります
- kernel: `SdReadFile`（任意ファイルの生読み込み）を追加、PCM
  コントローラを TXRX に切り替え、`MicStart` / `MicStop` と
  16 kHz マイクリングを実装
- ijb / talk / listen: `IJB_listen`、`IJB_listen_result`
  （認識結果を「直前の発話」へ登録）、`listen_key_puts`
  （キーバッファ注入）を追加。TALK 0 の画面表示を chibi の
  クレジットに変更

## 6. TALK（音声合成）の処理系

発話完了まで BASIC は停止し、ESC で中断します。発話は合成しながら
順次再生します（先頭から PCM リング経由で I2S へ流れるため、
長い文でも合成完了を待たずに鳴り始めます）。

```
TALK "KONNICHIWA"                       (talk.cpp)
  1. talkjam::convert()  ローマ字／半角カナ → 全角カナ文
                         （TalkJam 由来、koyori/talk_text.cpp。変換後1024バイトまで）
  2. talk_split()        句点・読点・！？、および30文字ごとに文へ分割
                         （chibi-yomi は1文32文字まで。文の間に 0.1 秒の無音を挿入）
  3. chibi_yomi_read()   1文ずつ読み（音素列）を推定（chibi-yomi。読みは1 shot、
                         文をまたぐ文脈は持たない＝TALK の短いフレーズに合わせた仕様）
  4. chibi_speak()       chibi-tts で 24 kHz モノラル PCM を合成
                         （パック済み TTS 重みは発話の最初の1文で展開し、残りは再利用）
  5. talk_sink()         PCM リング（sound.h）へ退避 → 48 kHz にアップサンプルして
                         I2S 出力へミックス（stage 31 の Koyori と同一の経路なので
                         音量・ESC の挙動は不変）
```

エンジン未初期化の状態で呼ぶと `CHIBI: loading models...` を表示して
モデルを読み込み、以後の呼び出しでは省略されます。LISTEN と
初期化経路は共用です。

## 7. LISTEN（音声認識）の処理系

```
LISTEN 5                                (listen.cpp)
  1. plat_mic_start()    ES8388 ADC のデジタル出力をアンミュート
                         （アナログ経路は常時給電済み。終了時に再度ミュート）
  2. kernel.cpp          PCM コントローラを TXRX に切り替え、48 kHz ステレオの
                         DMA RX を PutChunk() が受け、左スロットを 3 サンプル
                         移動平均で 16 kHz モノラルに間引き（リングは75秒、
                         満杯時ドロップの単一プロデューサ構成）
  3. listen_record()     録音バッファ（最大60秒）へ収集（毎秒「.」、ESC で打ち切り）
  4. chibi_recognize()   ESP32-S3 デモの process() と同じ前処理：無音クリップの
                         除去（ピーク<80）、端のトリム、ゲイン正規化
                         （22937/peak、1〜32倍にクランプ）、クリップ前後の
                         パディング → chibi-asr へ最大4クリップのバッチ推論
  5. 画面表示 ＋ 半角カナ変換 → キーバッファ注入 ＋ 直前の発話に登録
```

- 認識に使えるのは 0.25 秒（4,000 サンプル）以上の録音です。
  未満や無音のみの場合は `LISTEN ERR` を表示して何も流し込みません
- 認識は録音完了後に一括で実行します（録音中は推論しません）
- 半角カナ変換は JIS X 0201 のカナ（0xA1〜0xDF）で、濁点・半濁点は
  直後の `ﾞ`(0xDE) / `ﾟ`(0xDF) に分離します（`ガ` → `カﾞ`）。
  句読点などは半角カナの「。」(0xA1) に置き換え、漢字・英字は
  落とします（キーバッファと TALK 再発話にはカナ列を使うため）。
  ASCII はそのまま通ります
- マイク経路は本移植の新規実装で実機未確認です。録音が無音・ノイズに
  なる場合は `kernel.cpp` の `CPZSoundDevice::PutChunk` のスロット
  抽出ビット（現状 `(short)(pBuffer[i] & 0xFFFF)`）を確認してください
  （再生側は実機確認済み、取り側のみ未確定）

## 8. コード配置とブリッジ API

| パス | 内容 |
|---|---|
| `cardputerzero-basic/chibi/` | エンジン本体（Apache-2.0。CHIBI_CIRCLE 分岐の移植改変を含む） |
| `chibi/include/` | 公開ヘッダ（chibi_asr）と rANS 展開（`stream_weights.h`）、`fast_s3.h` |
| `chibi/src/asr/` | 認識器（recognizer / encoder / fbank / ctc / matmul_q4・q8 / nn_ops / subsample / kernels_ref / runtime） |
| `chibi/src/core/` | 合成（`synth.cpp`）、文分割（`segment.hpp`）、`decoder.inc`、`s3/`（`tts.cpp`、yomi） |
| `chibi/work/` | 生成モデルに対応する固定ヘッダ（ページ表・CRC: `asr_data.h`、声設定: `voice.h`、ステージ素材） |
| `cardputerzero-basic/chibi_bridge.cpp` | ブリッジ本体：モデルロード（SD→RAM、CRC32）、認識・読み・合成の C API |
| `cardputerzero-basic/talk.cpp` | TALK コマンド（変換・分割・PCM リングへのシンク、クレジット表示） |
| `cardputerzero-basic/listen.cpp` | LISTEN コマンド（録音、半角カナ変換、キーバッファ注入） |
| `cardputerzero-basic/kernel.cpp` | マイク入力（I2S RX ＋ ES8388 ADC、間引き）、`SdReadFile` |
| `cardputerzero-basic/plat_bridge.h` | kernel ⇔ BASIC／エンジン橋渡しの C API 宣言 |
| `cardputerzero-basic/koyori/talk_text.cpp` | ローマ字・半角カナ変換（TalkJam 由来、MIT） |

### chibi_bridge.cpp が提供する API

| 関数 | 役割 |
|---|---|
| `chibi_start()` / `chibi_ready()` | モデルロードと初期化（戻り値 0=成功、-1=カード、-2=ファイル無し、-3=CRC、-4=初期化失敗）／初期化済み判定 |
| `chibi_recognize(pcm, n, out_text, …, out_kana, …)` | 16 kHz モノラル PCM → 認識文とカナ（発話数を返す） |
| `chibi_yomi_read(text, phones, …, tokens, …)` | 1文 → 音素列（chibi-yomi） |
| `chibi_speak(phones, reuse, sink)` | 音素列 → 24 kHz PCM を sink へ（reuse=1 で重み再利用） |
| `chibi_set_yield_hook(fn)` | 推論中の yield 先（BASIC サービスのポンプ）を差し込む |

### 周辺のプラットフォーム API（`plat_bridge.h`）

| 関数 | 役割 |
|---|---|
| `plat_sd_read_file(path, data, max)` | ブートカード上の任意ファイルを生読み込み（モデルロード用） |
| `plat_mic_start/stop/read/level/active` | 16 kHz モノラルの録音リング制御 |

BASIC コア側は `IJB_talk` / `IJB_listen` / `IJB_listen_result`
（`basic.h` 宣言、`talk.cpp` / `listen.cpp` 実装）でつながっています。

## 9. エラー表示と対処

| 表示 | 意味・対処 |
|---|---|
| `CHIBI ERR: microSD not ready` | カード未挿し・マウント失敗。カードを挿し直す |
| `CHIBI ERR: model file missing` | `CPZB/CHIBI_*.BIN` が無い・サイズ不足。3点をコピーし直す |
| `CHIBI ERR: model CRC mismatch` | `CHIBI_TRIO.BIN` の CRC 不一致。再コピー |
| `CHIBI ERR: engine init failed` | エンジン初期化失敗（メモリ確保失敗など） |
| `CHIBI ERR: stream page` | rANS ページ展開の失敗（カード破損の可能性。ロード時 CRC を通るモデルでは通常発生しません） |
| `TALK ERR: …` / `LISTEN ERR: …` | 変換失敗・合成失敗・文字数超過・録音時間不足・認識不成立など個別の事由 |

## 10. ライセンスと利用条件

- エンジン・モデルは Apache-2.0 系、ローマ字・半角カナ変換器は
  MIT です。全文・出典の対応表は
  **[README-CPZ-BASIC.md](README-CPZ-BASIC.md) の「ライセンス」の節**が
  唯一の正式な一覧です
- `TALK 0` / `LISTEN 0` でもエンジン・声のクレジットを画面表示します
- 生成音声の扱い（個人利用・電子工作への組み込みはクレジット不要、
  公開動画・SNS 投稿での表示義務など）も
  [README-CPZ-BASIC.md](README-CPZ-BASIC.md) の同節を参照してください
- モデルはオフライン（microSD → RAM）で動作し、録音ファイルは
  作りません
