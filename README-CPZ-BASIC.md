# CPZ BASIC（CardputerZero向け非公式移植）

> **この文書はプロジェクト全体の README です**（ビルド手順、
> microSD への書き込み、ライセンス一覧、謝辞を含みます）。
> 音声機能（TALK／LISTEN）の解説は **[README.md](README.md)**
> を参照してください。

M5Stack **CardputerZero**（SoC は Raspberry Pi CM0）向けに、公式に
オープンソース化された IchigoJam_BASIC コアを使った BASIC インタプリタを
ベアメタル（OSなし）で移植したものです。製品名は **CPZ BASIC** で、
製品名・起動タイトルに「IchigoJam」の語は使っていません。

> **本プロジェクトは非公式の個人移植です。** 株式会社 jig.jp および
> M5Stack とは関係ありません。
> 「IchigoJam」は、株式会社 jig.jp の登録商標です。

## 概要

- BASIC 本体は、jig.jp がオープンソース化した公式の **IchigoJam_BASIC**
  ソースコード（MIT ライセンス）をそのまま使い、ハードウェア依存部分
  （画面・キーボード・ストレージ・音・GPIO まわり）を CardputerZero 向けに
  新規実装したものです
- 土台のベアメタルフレームワークは **Circle**（GPLv3）です
- 起動時のタイトル表示は「CPZ BASIC 1.0.0」です。帰属・
  ライセンス表示は本 README と `licenses/` に保持しています
- このリポジトリでは**ソースコードとビルド済み `kernel8.img`
  （`boot/kernel8.img`）**を公開しています。同梱バイナリを使えば
  ビルドは不要です。ただしブート用ファームウェアファイル4点は
  含めていないため、M5Stack 公式 OS イメージから用意する
  必要があります（後述）
- 変更・追加したコマンドの一覧は `docs/CPZ-BASIC命令表.txt`
  にあります
- 音声機能（TALK／LISTEN）に組み込んだ chibi TTS・ASR エンジンの
  移植の詳細は [README.md](README.md) にあります

## 必要なもの

- M5Stack CardputerZero 本体
- microSD カード（FAT32。動作確認は予備カードで行うことを推奨します。
  本体付属の OS カードは書き換えないでください）
- 音声モデル3点（stage 32 以降。TALK/LISTEN の初回呼び出し時に
  読み込みます。詳細は「音声モデルの配置」の節）:
  `CPZB/CHIBI_TRIO.BIN`（12,937,152 バイト）、
  `CPZB/CHIBI_TTS.BIN`（1,214,581 バイト）、
  `CPZB/CHIBI_DECODER.BIN`（375,104 バイト）
- HDMI モニタ（表示は内蔵 LCD だけでも可能ですが、初回確認は HDMI 推奨）
- USB キーボード（任意。内蔵キーボードだけでも操作できます）
- ビルド用 PC（自分でビルドする場合のみ。Linux 環境で確認）

## ソースの取得（自分でビルドする場合）

このリポジトリには本移植のプラットフォーム層ソース
（`cardputerzero-basic/`）とビルド済み `boot/kernel8.img` が
入っています。依存する2つの上流
ツリーは同梱せず、版を固定して各自で取得する形にしています
（それぞれ大きなプロジェクトで、独自のリポジトリとライセンスを
持つためです）。

```sh
./fetch_sources.sh
```

これで以下がこのフォルダ直下に揃います。

| ツリー | 取得先 | 固定版 |
|---|---|---|
| Circle | https://github.com/rsta2/circle | 51.1.1（commit `20bc3101116de089a9a6deb6d5d909725cbf26be`） |
| IchigoJam_BASIC | https://github.com/Canon-boy4/ichigojam-firm （公式 IchigoJam/ichigojam-firm のフォーク） | commit `f9a6dd8c82984b9d45147c345b2e77faea76d8d4` |

なお `fetch_sources.sh` は、取得直後の Circle に **`KERNEL_MAX_SIZE` を
2 MB → 6 MB に上げるパッチを自動で適用します**
（`circle/include/circle/sysconfig.h`）。stage 32 の chibi エンジンは
静的バッファ（LISTEN 録音バッファ、16 kHz マイク リングなど）で
カーネルの BSS 終端（`_end`）が約 5.71 MB になる一方、Circle の
`sysinit()` は `_end` が `MEM_KERNEL_END`（既定 2 MB）を超えると
**画面出力の前に無音で halt する**ためです（症状は黒画面のまま。
このパッチを外してビルドすると起動しません）。

音声モデルの生成には上の2つに加えて
https://github.com/Corvelis/chibi-asr-tts-esp32 （commit
`db6760ec1a833b94bf6e16b1458b0598e1ca2a16`）を使用します。
`./fetch_chibi_models.sh` が clone からモデル生成、`chibi-models/`
への配置までを行います（Python 3.10〜3.12、numpy、curl、
C++17 コンパイラが必要。初回は Hugging Face から約 25 MB の
モデル入力を取得します）。

## ビルド手順

ツールチェーンは **Arm GNU Toolchain 13.3.Rel1**
（`aarch64-none-elf`、x86_64 ホスト版）で確認しています。

```sh
export PATH=<toolchain>/bin:$PATH

# 1. Circle 本体と使う addon をビルド
cd circle
./configure -r 3 -p aarch64-none-elf-
./makeall
make -C addon/SDCard
make -C addon/fatfs
cd ..

# 2. 本移植をビルド
cd cardputerzero-basic
make
# → kernel8.img ができます
```

- `RASPPI=3` / `AARCH=64` は `./configure -r 3` で設定されます
  （CM0 は Pi Zero 2 W と同一シリコン系統のため）
- BASIC コアのヘッダは `../ichigojam-firm/IchigoJam_BASIC` から
  読み取り専用で使います。ただし `basic.h`、`ram.h`、`psg.h`、
  `tokens_v1.5.h` の4ファイルは変更を入れた移植側コピーを
  `cardputerzero-basic/` 内に持ちます（各ファイル冒頭に変更点の
  説明があります）
- 同梱の `boot/kernel8.img` は上記手順でビルドしたものと
  同一です（対応ソースは本リポジトリと固定コミットの上流。
  stage 32 版のサイズは 959,664 バイトで、音声モデルは内蔵せず
  カードの `CPZB/` フォルダから読み込みます）

## ブート用ファームウェアファイルの用意

CardputerZero の起動には、Raspberry Pi 用ブートファイル4点が
別途必要です。**このリポジトリには含めていません。**
M5Stack 公式 OS イメージから取り出してください。

必要なファイル（公式 OS イメージの第1パーティション＝FAT 領域の
ルートにあります）:

- `bootcode.bin`
- `start.elf`
- `fixup.dat`
- `bcm2710-rpi-cm0.dtb`

取り出し方は、公式イメージを書いた microSD を PC で開くか、
イメージファイルの FAT パーティションをマウントするのが簡単です。
公式イメージは M5Stack の配布（M5 Imager の OS 一覧、または
CardputerZero の公式ドキュメント）から入手できます。

注意:

- `start.elf` / `fixup.dat` は M5Stack が自家ビルドしたもので、
  **上流 Raspberry Pi 公式ファームウェアのものでは本機が起動しない**
  ことを実機で確認しています。必ず公式 OS イメージから取り出した
  ものを使ってください
- この2ファイルの再配布条件が公表されていないため、本リポジトリ
  では同梱・再配布を行いません

## 書き込み手順

FAT32 の microSD のルート直下に、次の6ファイルを置くだけです
（この方法は全開発段階で実機確認済みです）。

| ファイル | 出所 |
|---|---|
| `bootcode.bin` | 公式 OS イメージから取り出し |
| `start.elf` | 公式 OS イメージから取り出し |
| `fixup.dat` | 公式 OS イメージから取り出し |
| `bcm2710-rpi-cm0.dtb` | 公式 OS イメージから取り出し |
| `config.txt` | 本リポジトリの `boot/config.txt` |
| `kernel8.img` | 本リポジトリの `boot/kernel8.img`（または上記手順でビルド） |

カードを本体に挿して電源を入れると、CPZ BASIC が起動します。

- USB キーボードを使う場合は、**電源を入れる前に**左側面の
  USB-A ポートへ接続し、本体左側の Host/Slave スイッチを
  Host 側にしてください（起動後の後挿しでは入力できない場合が
  あることを確認しています）
## 音声モデルの配置（stage 32）

TALK（音声合成）と LISTEN（音声認識）は、初回呼び出し時に
microSD の `CPZB/` フォルダから音声モデルを読み込みます
（モデルの生成方法・中身・CRC 検証の詳細は
[README.md](README.md)）。
`./fetch_chibi_models.sh` が生成した
`chibi-models/` 内の3ファイルを、カードの `CPZB/` フォルダへ
コピーしてください（ファイル名は大文字のまま）:

| ファイル | サイズ | 内容 |
|---|---|---|
| `CPZB/CHIBI_TRIO.BIN` | 12,937,152 バイト | 音声認識（chibi-asr）と読み推定（chibi-yomi）の重み（rANS 圧縮、層ごと展開） |
| `CPZB/CHIBI_TTS.BIN` | 1,214,581 バイト | 音声合成（chibi-tts、声「あいろぐ」）の重み |
| `CPZB/CHIBI_DECODER.BIN` | 375,104 バイト | 合成の蒸留デコーダ |

- ファイルが無い・読み込み途中で止まった・CRC が合わない場合は
  画面にエラーが出て、TALK/LISTEN は実行されません（カードを
  挿し直すか、ファイルをコピーし直してください）
- モデルは RAM（Pi CM0 は 512 MB）に載せて動かします。
  flash や PSRAM の容量制約がある ESP32-S3 対象のオリジナルと
  異なり、CardputerZero では SD から丸ごと読み込む構成にしています
- 初回の TALK/LISTEN は SD 読み込み（12.9 MB）のため数秒かかります。
  2回目以降は既に載っているモデルを使います

- `CPZB` フォルダは SAVE/LOAD の初回アクセス時に自動作成されます
- 1ファイルの img にまとめて M5 Imager の「カスタムイメージを使う」
  から書き込む方法でも起動することを実機確認していますが、
  ブート用ファームウェアの再配布条件が未確認のため img
  ファイル自体は配布していません。`boot/config.txt` の
  `kernel=kernel8.img` が同梱バイナリを指します

## 実装状況

実機確認済み:

- 起動、HDMI 表示（640×480）、USB キーボード入力
- Raspberry Pi Zero 2W でもそのまま起動し、HDMI 表示と
  USB キーボード入力が動作（2026-12-19 実機確認。
  CardputerZero 固有の内蔵 LCD・内蔵キーボード等は当然ながら
  使えません）
- 内蔵 LCD（ST7789v3、320×170、8×8px フォントで21行表示＋
  カーソル行追従）
- 内蔵キーボード（TCA8418、shift/fn/sym のラッチと LED 表示。
  sym 層はキートップの青字刻印どおり）
- プログラム領域 8192 バイト（`?FREE()` で確認）
- SAVE/LOAD：microSD の `CPZB/CPZBnn.TXT`（テキスト形式、
  PC のエディタで編集可）
- KBD コマンド：配列設定を `CPZB/KBD.TXT` に保存し起動時に復元
  （対象は USB キーボードのみ。内蔵キーボードは US 固定。
  `?VER(2)` は実際の配列を返します）
- サウンド：ES8389 コーデック＋I2S で BEEP/PLAY を再生。
  ウェーブテーブル合成（倍音＋ADSR）で、MML 拡張の
  `@`（楽器切り替え9種）と `V`（音量0〜15）が使えます
- 音声合成 `TALK`（stage 32 でエンジンを chibi-tts ＋ chibi-yomi に
  差し替え・**実機未確認**）：声は「あいろぐ」。コマンドの表面は
  stage 31 と同じで、`TALK "KONNICHIWA"` のようにローマ字または
  半角カナで指定し、内蔵スピーカーから発声します（全角カナ不可）。
  引数なしで直前の発話を繰り返し、`TALK 1`〜`7` で内蔵サンプル、
  `TALK 0` でクレジット表示、発話中は ESC で中断、音量は MML の
  `V` に追従します
- 音声認識 `LISTEN`（stage 32 追加・**実機未確認**）：
  `LISTEN [秒]`（1〜60、省略 5）で本体マイクから録音し、
  chibi-asr で認識します。認識文を画面に表示し、半角カナを
  キー入力バッファへ流し込むので、次の INPUT やコマンド入力に
  貼り付きます。認識結果は直前の発話にも登録されるため、
  `LISTEN 5:TALK` と書くとオウム返しになります。`LISTEN 0` で
  クレジット表示、録音中は毎秒1個の「.」を表示、ESC で
  打ち切り（プログラムも停止）します
- 2コマンドの処理系（パイプライン、マイク経路の新規実装、
  モデルのロードと CRC 検証、エラーと対処、ライセンス）の詳細は
  **[README.md](README.md)** を参照してください
- 起動タイトル「CPZ BASIC 1.0.0」にバッテリー残量％を併記
- 表示切り替え `SWITCH`（0=内蔵LCD／1=HDMI／2=外付けLCD）と
  別名 `LCD`（0=内蔵／1・2=外付け）。外付け未接続で外付けを
  指定すると Illegal argument エラーで止まり、現在の表示は
  維持されます。引数なし `SWITCH` は外付けが無ければ飛ばして
  内蔵⇔HDMI を循環します（外付け接続時の自動判別は下記）

- Grove 端子の PbHub（I2C 0x61）経由
  IN()/ANA()/OUT/PWM/CLO/WS.LED（2026-12-18 実機確認。
  OUT/PWM/CLO はテスター電圧値の報告なし。未接続ポートの
  入力ビットは浮いて変動することがあります）
- LED コマンド（内蔵キーボードの sym LED を流用。
  2026-12-18 実機確認）
- Grove 端子の UART／BPS（2026-12-18 黄白短絡の
  ループバックで確認：初期値115200と9600の両方で
  送信文字列がそのまま戻り、受信がキー入力へ合流。
  ボーレートの絶対値と BPS 第2引数の I2C クロック変更は
  相手機器なしのため未確認）
- EXT 端子の I2C（pin8=SDA／pin10=SCL、レベル
  トランスレータ経由。2026-12-18 に RFID2（0x28）を
  EXT 結線して I2C スキャンで応答を確認）

実装済み・実機未確認（確認が取れ次第更新します）:

- Grove／PbHub まわりで残る注記は、UART のボーレート
  絶対値と BPS 第2引数（I2C クロック変更）のみ
  （相手機器なしのため未確認。PbHub 経由の
  IN()/ANA()/OUT/PWM/CLO/WS.LED と汎用 I2CR()/I2CW()、
  UART／BPS のループバックは 2026-12-18 実機確認済み。
  PRINT を挟むと2回目以降の PbHub コマンドが無反応になる
  不具合（Grove の UART/I2C 切替漏れ）は stage28 で
  修正済み）
- EXT 端子の外付け LCD（ILI9341／ST7796 を ID 読み2回一致で
  自動判別。結線は先行事例 CardputerZero_DisplayMOD 準拠で
  RESET=pin5／DC=pin3／LED=pin1／CS=pin13。接続時の判別と
  バックライト追従は未確認。実機確認は年明け予定です）
- EXT 端子の汎用入出力ポート13〜15は 2026-12-18
  実機確認済み。ポート16（pin13/G7、TXB0104
  レベルシフタ経由）は現状、出力・入力とも GPIO
  として使えません（出力0で約1.5Vと Low へ落ちず、
  10kΩ 経由で GND へつないでも IN(16) は1のまま。
  コード側にモードがずれる経路は見つからず、
  TXB0104 経路側のハード要因とみられますが断定は
  していません）。pin13 は外付け LCD の CS でも
  あるため、外付け LCD 自動判別が失敗する場合は
  この経路が原因候補になります（外付け LCD 選択中は
  排他でエラー）

主な制限:

- `USR()` は常に 0 を返します／`SLEEP` は即時復帰します
- `BTN()` は USB キーボード側の状態だけを見ます
- DAC / MOTOR / IOT 系コマンドは削除されています（実行すると
  Syntax error）。この基板には DAC が無く、EXT 端子を LCD 用に
  使うため Grove 以外の入出力が無いことによる整理です
- プログラム領域の拡大に伴い、LIST 領域より後ろを PEEK/POKE で
  直接触るプログラムはアドレスが変わります（例：キー状態は
  `#1002` から `#2C02`）。通常の BASIC プログラムには影響
  ありません
- ヘッドホン挿入時のスピーカー自動ミュート（HP_DET）は未実装です
- PLAY は単一チャンネルです

## ライセンス

構成要素ごとにライセンスが異なります。

| 要素 | ライセンス | 備考 |
|---|---|---|
| 本移植のプラットフォーム層（`cardputerzero-basic/`、`boot/`、本 README 等） | GPLv3 | Circle と結合した成果物全体として GPLv3 で公開します（`LICENSE` が GPLv3 全文） |
| IchigoJam_BASIC コア | MIT | Copyright (c) 2014-2024 the IchigoJam authors。全文は `licenses/LICENSE-MIT-IchigoJam.txt`。`basic.h` / `ram.h` / `psg.h` / `tokens_v1.5.h` の移植側コピーも MIT の表示を保持しています |
| Circle | GPLv3 | https://github.com/rsta2/circle |
| FatFs（Circle addon 経由で使用） | ChaN の許諾型（表示保持で再配布可） | 全文は `licenses/LICENSE-FatFs.txt` |
| Raspberry Pi ブートファームウェア | LICENCE.broadcom | 全文は `licenses/LICENCE.broadcom`。本リポジトリにはバイナリ自体を含めていません |
| ES8389 初期化レジスタ列 | — | Linux カーネルのメインラインドライバ（`sound/soc/codecs/es8389.c`、GPL-2.0）の公開情報を参照してレジスタ値を転記したものです。出典は `kernel.cpp` 内のコメントに明記しています |
| chibi エンジン（`cardputerzero-basic/chibi/`、TALK/LISTEN の ASR・Yomi・TTS。stage 32） | Apache-2.0 | chibi シリーズ（Copyright 2026 Sakasegawa）、ESP32-S3 ASR ポート（nnn112358 さん、https://github.com/nnn112358/Chibi-ASR_for_M5CoreP4X ）、パッケージング（Corvelis、https://github.com/Corvelis/chibi-asr-tts-esp32 ）。移植側の改変（Circle/AArch64 向け CHIBI_CIRCLE 分岐、SD ロード、単一コード逐次化）も含む。各ファイル冒頭の SPDX 表示を保持 |
| chibi 音声モデル（`chibi-models/`、microSD の CHIBI_*.BIN） | Apache-2.0 系 | chibi-asr / chibi-yomi（https://huggingface.co/simulacra-inc/chibi-asr 、chibi-yomi）、chibi-tts 声「あいろぐ」（https://huggingface.co/AILogDev/chibi-tts-ailog ）。生成ツールは chibi-asr-tts-esp32 の tools/prepare.py（入力リビジョン固定・SHA-256 検証付き） |
| ローマ字・半角カナ変換器（`cardputerzero-basic/koyori/talk_text.cpp/.h`） | MIT | TalkJam（https://github.com/tomos2027/TalkJam）から取り込み。全文は `cardputerzero-basic/koyori/LICENSE-TalkJam`。stage 31 まで同梱の Koyori-TTS Nano 本体（`koyori/src/`、`koyori/models/`）はビルドから外しましたが、フォルダとライセンス文書は stage 31 の記録として残しています（Apache-2.0 / Koyori Model License 1.0） |

音声合成（TALK）の利用条件と権利表示:

- 音声合成（TALK）：chibi-tts、声「あいろぐ」（AILogDev/
  chibi-tts-ailog、Apache-2.0）。エンジンは chibi シリーズ
  （逆瀬川さん）とその ESP32-S3 ポート（nnn112358 さん・
  Corvelis さん、Apache-2.0）です
- 音声認識（LISTEN）：chibi-asr（同上、Apache-2.0）
- モデルはオフライン（microSD から RAM へのロード）で動作し、
  録音ファイルは作りません
- 個人利用・電子工作への組み込みだけなら、生成音声の
  クレジットは不要です
- 生成音声を含む動画・SNS 投稿等を公開する場合は、視聴者が
  確認できる場所にソフト名・開発者名を記載してください
  （`TALK 0` / `LISTEN 0` の画面表示でも確認できます）
- 本ソフト／音声モデル自体を再配布する場合は（無償でも）、
  利用者が必ず目にする場所に利用条件と権利表示を置いて
  ください。本リポジトリでは本 README と `TALK 0` の画面
  表示、`cardputerzero-basic/chibi/` 内の各ファイル冒頭の
  SPDX 表示で対応しています

お願いと注意:

- jig.jp／B Inc. には、名称に「IchigoJam」を含むものを
  公開・配布する場合のライセンス制度（1ライセンスにつき
  150円・税別）があります。本プロジェクトは製品名・起動
  タイトルに「IchigoJam」の語を使わない「CPZ BASIC」として
  おり、この扱い（ソースと `kernel8.img` の無償公開を
  含む）については 2026-12-17 に B Inc. へ確認し、
  ライセンス不要との回答をいただいています。名称に
  「IchigoJam」を含む形で再配布・派生公開する場合は、
  事前に ichigojam@jig.jp へ確認してください
- 「CardputerZero」「M5Stack」「Raspberry Pi」は各社の商標です。
  本プロジェクトは各社の公式製品ではありません

## 謝辞・出典

- IchigoJam BASIC：jig.jp および IchigoJam authors、
  Canon-boy4 氏の ichigojam-firm フォーク（IchigoJam_P /
  GivetakeJam_P の移植手法も参考にしました）
- Circle：Rene Stange 氏ほか Circle contributors
- ハードウェア情報：M5Stack 公式ドキュメント・PinMap・回路図、
  m5stack/m5stack-linux-dtoverlays
- 音声エンジン：chibi シリーズ（逆瀬川さん）、ESP32-S3 ASR
  ポート（nnn112358 さん）、chibi-asr-tts-esp32 のパッケージ
  （Corvelis さん）、声「あいろぐ」（AILogDev）
- 音声合成の組み込み事例：TalkJam（tomos2027 氏、IJM5Stack への
  TALK 組み込み。同梱のローマ字・半角カナ変換器の由来）、
  stage 31 までの Koyori-TTS Nano（yossy 氏、話者つくよみちゃん）
