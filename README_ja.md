<!-- This file is the Japanese translation of README.md. When you change either README, update the other so both languages stay in sync. -->

# HOOPS AI native bridge

**言語 / Languages:** [English](README.md) | 日本語

ネイティブの Windows/Linux アプリケーションから **HOOPS AI をインプロセスで呼び出せる**ようにするリファレンス実装です。Web サーバーも HTTP も、別プロセスの Python も必要ありません。単一の共有ライブラリが CPython インタープリタを埋め込み、`hoops_ai` をインポートし、素の **C ABI** を公開します。そのため、呼び出し側のアプリケーションは Python や PyTorch を一切意識しません。

このライブラリは、ほかの HOOPS SDK と同じ形式 — `include` / `lib` / `bin` のパッケージ — で提供されます。ヘッダーをインクルードし、（Windows では）`lib` にリンクし、`bin` にある DLL／共有オブジェクトを自分のバイナリと一緒に配布します。

> **これは出発点であり、製品ではありません。** HOOPS AI のすべての機能を網羅しているわけではなく、ここで使用している学習済みモデル（`ts3d_162k_mfr.ckpt`、`HOOPS_Embeddings_SIGNAL_v3.ckpt` — 1.1 では `ts3d_2M_hoops_embeddings_SIGNAL-preview.ckpt`）は HOOPS AI チュートリアルに同梱されているものです。出荷する製品には、チュートリアルのモデルをそのまま使うのではなく、独自の付加価値 — 自社の CAD データで再学習したモデル、独自の推論ロジック、UI 統合 — が必要です。このリポジトリは、自分専用のブリッジを構築するためのリファレンスとして使い、製品に必要な機能を残しつつ、独自の機能を追加してください。

このブリッジの背景と設計に関する議論については、
[Using HOOPS AI from a Fully Local Desktop Application](https://forum.techsoft3d.com/t/using-hoops-ai-from-a-fully-local-desktop-application/5200)
を、またこのブリッジを使って構築したアプリケーションについては
[HOOPS AI Inside a HOOPS Visualize Desktop + Exchange Application](https://forum.techsoft3d.com/t/hoops-ai-inside-a-hoops-visualize-desktop-exchange-application-similar-part-search-across-10-000-cad-files/5203)
を参照してください。

## 検証済みの内容

- MFR（面ごとの特徴分類）、形状類似度、類似部品検索（FAISS）、アセンブリ間検索 — これらすべてをネイティブの C++ クライアントから呼び出すこと。
- 同一のソースからの Windows（x86_64）と Linux（Ubuntu 24.04）のビルド。
- HOOPS AI 1.1.0 と 1.2.0（1.2.0 では `index-add-folder`（50 ファイル）、`index-search`、`index-info` を実測）。
- **再配布**: ビルド済みのクライアント、ブリッジ、および HOOPS AI の `site-packages` の必要なサブセットをパッケージ化し、HOOPS AI がインストールされておらず開発用の venv も参照しないマシンで実行すること。
- CPU 推論のみ。GPU は未検証です。

## 仕組み

### アーキテクチャ

```text
Client application  (C/C++, C#, Qt, MFC, WPF, console)
        |  C ABI  (plain C functions only)
hoops_ai_bridge     (.dll / .so — embeds one CPython interpreter)
        |  import
HOOPS AI            (Python / PyTorch)
```

3 つのレイヤーはすべて同一プロセス内で動作します。

- ライブラリ内で 1 つの CPython インタープリタが初期化され（`Py_InitializeEx`）、venv の `site-packages` が `sys.path` に追加され、`hoops_ai` が通常どおりインポートされます。
- `include/hoops_ai_bridge.h` が、公開される `HoopsAI_*` 関数とその契約の**唯一の信頼できる情報源（single source of truth）**です。この一覧はブリッジが機能を増やすにつれて拡張されるため、ここでは意図的に重複させていません。
- **CAD アクセスは共有されます。** MFR（`FlowInference`）と形状埋め込み（`HOOPSEmbeddings`）は、どちらも `HOOPSLoader` を必要とします。ブリッジは呼び出しごとにローダーを生成するのではなく、1 つを遅延生成して同じインスタンスを両者に渡します（`src/hoops_ai_bridge.cpp` の `GetSharedCADLoader()`）。これが可能なのは、`HOOPSEmbeddings` のコンストラクタがオプションの `cad_loader` を受け取るためです。

### C ABI は Python のラッパーではなく、コマンドレベルの API です

これは意図的な設計方針です。公開される各 `HoopsAI_*` 関数は、クライアントが考える単位での 1 つの高レベルな操作 —「この CAD ファイルをインデックスに追加してサムネイルを描画する」「類似するアセンブリを検索する」— であり、ブリッジはその操作に必要な複数の `hoops_ai` 呼び出し（ローダーの生成、埋め込みとバッチ処理、FAISS への upsert とアトミックな保存、サムネイル生成、マッチャーの構築など）を内部でまとめて取り仕切ります。

これにより、呼び出し側は Python／PyTorch／FAISS の概念を意識せずに済み、本来は多数連鎖する SDK 呼び出しが 1 回の呼び出しにまとまり、クライアントとの契約を壊さずにブリッジの内部実装を変更できます。製品化の際は、HOOPS AI の内部をそのまま再公開するのではなく、こうしたコマンドを**自社製品の機能**に合わせて形づくり続けてください。

### 機能をブリッジする 2 つの方法

ブリッジしたい機能のすべてが、コンパイル済みの `hoops_ai` パッケージ内にあるとは限りません。どちらのパターンが当てはまるかは、その機能がインポート可能なモジュールとして存在するかどうかだけで決まります。

- **パターン A — コンパイル済みの `hoops_ai` API をインポートする**（既定）。ブリッジは該当するサブモジュール（`hoops_ai.ml.embeddings`、`hoops_ai.cadaccess`、`hoops_ai.ml.CADSearch` など）をインポートし、得られたオブジェクトを C++ から操作します。MFR、形状埋め込み、FAISS インデックス操作で使用します。

- **パターン B — チュートリアルの Python ソースを埋め込んで `exec` する**（現時点ではアセンブリ間検索のみ）。`AssemblyMatcher` — アセンブリ検索のリファレンス実装（部品レベルのハンガリアンマッチング、TF-IDF による希少部品の重み付け、bag-of-parts による構成スコアリング）— は、インポート可能なモジュールではなく*チュートリアルのソース*（`HOOPS-AI-tutorials/embeddings_pipeline/assembly_matcher.py`）として提供されています。インポートできるものがないため、ソース自体を持ち運ぶ必要があります。すなわち、`src/assembly_matcher_py.h` に C の文字列リテラルとしてそのまま取り込まれ、初回使用時に一度だけ `PyRun_String` でプライベートな名前空間に `exec` されます。インデックスごとのマッチャーキャッシュにより、一度きりの IDF／k-means の構築は初回呼び出しのみのコストで済みます。

  > **トレードオフ**: 埋め込まれたコピーは、上流のチュートリアルが変わるたびに再同期する必要があり、コンパイル時にはそのずれを検知できません。`src/assembly_matcher_py.h` は**チュートリアルファイルから自動生成されます** — 手作業で編集せず、チュートリアルを編集して再生成してください。将来のリリースで `AssemblyMatcher` がコンパイル済みの `hoops_ai` パッケージに昇格した場合、この機能はパターン A に移行すべきです。

### 知っておくとよいこと

- `hoops_ai` は、それ自体が **Nuitka でコンパイルされたネイティブ拡張**です（Windows:
  `hoops_ai.cp312-win_amd64.pyd`、Linux: `hoops_ai.cpython-312-x86_64-linux-gnu.so`。ファイル名はバージョンによって異なります）。ソースは非公開ですが、`import hoops_ai` は通常どおり動作します。
- 推論エンジンは ONNX Runtime ではなく **PyTorch／PyTorch Geometric** です。したがって現実的なアプローチは、「モデルだけを C++ に持ち込む」のではなく「Python ごと埋め込む」ことになります。
- [Supported platforms](https://docs.techsoft3d.com/hoops/ai/getting_started/supported_platforms.html):
  Windows x86_64 と GNU/Linux（x86_64、arm64-v8a。Ubuntu 22.04 LTS 以降）。これがブリッジが当初からクロスプラットフォームである理由です。

## リポジトリ構成

```text
hoops_ai_native_bridge/
├── CMakeLists.txt              # Builds hoops_ai_bridge only (Windows/Linux). Does not build the sample.
├── include/
│   ├── hoops_ai_bridge.h       # C ABI — the API reference for callers
│   ├── hoops_license.h.example # Template for embedding a license key at build time
│   └── hoops_license.h         # Your key (copy of the above; .gitignore'd)
├── src/
│   ├── hoops_ai_bridge.cpp     # CPython embedding + hoops_ai calls
│   └── assembly_matcher_py.h   # Auto-generated: AssemblyMatcher tutorial source as a C string
├── samples/
│   ├── CMakeLists.txt          # Standalone build for test_client (links the already-built bridge)
│   └── test_client.cpp         # Console client used to verify each feature
├── lib/win64/
│   └── hoops_ai_bridge.lib     # Windows import library (committed, so external projects can link)
├── bin/
│   ├── win64/                  # hoops_ai_bridge.dll (committed) + test_client.exe (never committed)
│   └── linux64/                # libhoops_ai_bridge.so (committed) + test_client (never committed)
└── tools/
    ├── trace_modules.py        # Measures which Python modules your features actually import
    ├── build_redist_package.ps1 / .sh   # Assembles the redistribution staging directory
    ├── redist_README.md.example # Template README to ship inside the package
    └── repro_plain_python.py   # Debug aid: run the same calls in plain Python for a full traceback
```

> **セキュリティに関する注意**: コミットされるのは共有ライブラリと Windows のインポートライブラリだけです。それらの公開 C ABI にはライセンスキーは埋め込まれておらず、呼び出し側が実行時に渡します。`test_client` は**決してコミットしてはいけません**。これは `include/hoops_license.h` から実際のライセンスキーをコンパイル時に埋め込むためです。`.gitignore` がこれ（および `.exp`／`.pdb` ファイル）を除外しています。push する前に `git status` を確認してください。

## 前提条件

HOOPS AI が公式の手順でインストール済みであること — つまり、`pip install "hoops-ai[all]"` で作成された Python 3.12 の venv があること。そのインストールでは Python 3.12 が必要なので、別途 Python をセットアップする必要はありません。以下では、`HOOPS_AI_HOME` はその venv を `.venv/` として含むフォルダー（インストール手順書のとおりに作った venv の親。例: `C:\SDK\HOOPS_AI\V1.2` や `/opt/hoops_ai/V1.2`）を指します。ブリッジは `HOOPS_AI_HOME/.venv` の `site-packages` から `hoops_ai` を読み込みます。チェックポイントはここからは探さず、`test_client` の引数にフルパスで渡します。

チェックポイントの場所はバージョンによって異なります。

- **1.2**: [HOOPS-AI-tutorials](https://github.com/techsoft3d/HOOPS-AI-tutorials) リポジトリの `packages/trained_ml_models/`（例: `C:\SDK\HOOPS_AI\V1.2\HOOPS-AI-tutorials\packages\trained_ml_models`）。チュートリアル用データの入手方法は [HOOPS AI tutorials](https://docs.techsoft3d.com/hoops/ai/tutorials/index.html) を参照してください。
- **1.1**: venv と同じフォルダーの `<HOOPS_AI_HOME>/packages/trained_ml_models/`（例: `C:\SDK\HOOPS_AI\V1.1\packages\trained_ml_models`）。

以下の例では、チェックポイントのフォルダーを別の変数 `MODELS` で表します。

> **1.1 から 1.2 への移行**: インデックスを作り直してください。1.1 で作ったインデックスは読み込めますが、ベクトルは別のモデルによるものなので、1.2 の埋め込みと混ぜてはいけません。

対象の Linux ディストリビューションは **Ubuntu 24.04 LTS** で、既定の Python は 3.12 です。まずビルドツールをインストールします。

```bash
sudo apt install -y cmake g++ python3.12-dev
```

- `cmake` は最小構成のインストールには含まれていません。これがないと `cmake -S . -B build` は構成前に中断します。
- `g++` は一部の最小構成のインストールには含まれていません（`gcc` はあっても `g++` がないことがあります）。この場合 CMake は `No CMAKE_CXX_COMPILER could be found` で失敗します。
- `python3.12-dev` は、`find_package(Python3 3.12 EXACT REQUIRED COMPONENTS Development)` が必要とするヘッダーと共有ライブラリ `libpython3.12.so` を提供します — venv だけでは不十分です。Ubuntu 24.04 では、これは `--enable-shared` でビルドされた標準の apt パッケージなので、ブリッジ（`.so`）はこれに問題なくリンクします。

> 24.04 ではない場合は？ 3.12 が既定の Python でない環境では、`python3.12-dev` が apt から入手できないことがあり、手作業でビルドした Python を `--enable-shared` で構成する必要があります（静的ライブラリのみの `libpython3.12.a` は、`relocation R_X86_64_TPOFF32 ... can not be used when making a shared object` が出て共有ライブラリへのリンクに失敗します）。

> **ヘッドレス**の Linux マシンでは、`DISPLAY` が未設定のときにライセンス検証が `INVALID` を返すことがあります。その設定については別途説明します。

## ビルド

独立した 2 つのステップがあります。再配布可能なブリッジライブラリだけが必要な場合 — たとえば Qt プロジェクトからリンクする場合 — はステップ 1 だけで十分です。

### ステップ 1: ブリッジ

**Windows**（Visual Studio 2022。Developer Command Prompt と PowerShell のどちらでも動作します）:

```bat
cmake -S . -B build -G "Visual Studio 17 2022" -A x64
cmake --build build --config Release
```

Windows では、`find_package(Python3 3.12 EXACT ...)` が登録済みの Python 3.12（python.org のインストーラーは PEP 514 レジストリに自身を登録します）を、その `Development` コンポーネントも含めて自動検出するため、**`-DPython3_ROOT_DIR` は通常は不要です**。自動検出に失敗したり、誤ったインタープリタが選ばれたりした場合 — たとえば複数の Python 3.12 がインストールされている場合や、開発用ファイルが欠けているものがある場合 — にのみ指定してください。

```bat
cmake -S . -B build -G "Visual Studio 17 2022" -A x64 -DPython3_ROOT_DIR="<Python 3.12 install dir>"
```

そのパスをハードコードしないでください。python.org インストーラーの配置先は、バージョンやオプション（ユーザー単位、全ユーザー、または新しい「Python Install Manager」）によって異なります。次のコマンドで確認します。

```powershell
py -3.12 -c "import sys; print(sys.base_prefix)"
```

**Linux** — まず既存の HOOPS AI venv をアクティブにします（新しく作らないでください）。CMake は PATH 上の `python3` を見つけるため、ここでも `-DPython3_ROOT_DIR` は通常は不要です。

```bash
export HOOPS_AI_HOME=/path/to/HOOPS_AI/V1.2
source "$HOOPS_AI_HOME/.venv/bin/activate"
python -c "import hoops_ai; print(hoops_ai.__version__)"   # sanity check

cmake -S . -B build
cmake --build build
```

**確認。** ビルドは `bin/win64/` と `lib/win64/`（または `bin/linux64/`）に直接書き出します — `CMakeLists.txt` が構成ごとの出力パスを上書きするため、`build/Release/` の下には何も出力されません。

**Windows**:

```powershell
dir bin\win64\hoops_ai_bridge.dll, lib\win64\hoops_ai_bridge.lib
```

**Linux**:

```bash
ls -l bin/linux64/libhoops_ai_bridge.so
```

### ステップ 2: テストクライアント

`samples/` は**独立したスタンドアロンの CMake プロジェクト**で、ルートのビルドには含まれません。ステップ 1 の後にビルドしてください。

まずライセンスキーを配置します。これはブリッジではなくクライアントに必要なもので、環境変数によるフォールバックはないため、キーはこのヘッダーに記述する必要があります。

**Windows**:

```bat
copy include\hoops_license.h.example include\hoops_license.h
:: then edit include\hoops_license.h and set:  #define HOOPS_LICENSE "your actual key"
```

**Linux**:

```bash
cp include/hoops_license.h.example include/hoops_license.h
# then edit include/hoops_license.h and set:  #define HOOPS_LICENSE "your actual key"
```

続いてビルドします。**Windows**:

```bat
cmake -S samples -B samples/build -G "Visual Studio 17 2022" -A x64
cmake --build samples/build --config Release
```

**Linux**:

```bash
cmake -S samples -B samples/build
cmake --build samples/build
```

ここでは `-DPython3_ROOT_DIR` は不要です。サンプルはビルド済みのブリッジにリンクするだけで、Python 自体を埋め込まないためです。バイナリは、ブリッジライブラリの隣の `bin/win64/test_client.exe` または `bin/linux64/test_client` に出力されます。

## テストクライアントの実行

実行時に `HOOPS_AI_HOME` を設定します。クライアントはそこから `site-packages` を導出します（Windows では
`<HOOPS_AI_HOME>\.venv\Lib\site-packages`、
Linux では `<HOOPS_AI_HOME>/.venv/lib/python3.12/site-packages`）。ライセンスキーはすでにコンパイル時に埋め込まれています。

`HOOPS_AI_PYTHON_HOME` は **Windows では任意**です。未設定の場合、ブリッジは PEP 514 レジストリ（`HKCU`/`HKLM\Software\Python\PythonCore\3.12\InstallPath`）から Python 3.12 を自動検出し、`python312.dll` が実際にそこに存在する場合にのみその結果を使用します。`pyvenv.cfg` には依存しません。自動検出に失敗した場合にのみ、明示的に設定してください。Linux では無視されます。

**Windows（PowerShell）**:

```powershell
$env:HOOPS_AI_HOME = "<HOOPS_AI_HOME>"
```

**Linux**:

```bash
export HOOPS_AI_HOME=/path/to/HOOPS_AI/V1.2
export DISPLAY=:99      # headless only; Xvfb must already be running
```

> **Windows の落とし穴**: PowerShell には独自の `set`（`Set-Variable` のエイリアス）があるため、
> `set HOOPS_AI_HOME=...` は環境変数ではなく PowerShell 変数を何も告げずに作成してしまい、子プロセスはその後 `ModuleNotFoundError: No module named 'hoops_ai'` という紛らわしいエラーで失敗します。PowerShell では
> `$env:NAME = "value"` を、`cmd.exe` では `set NAME=value` を使ってください。`setx` や GUI で設定した変数は、すでに開いているシェルには反映されません。

### サブコマンド

引数なしで実行すると使い方を表示します。

| サブコマンド | 引数 | 動作 |
|---|---|---|
| `mfr` | `<cad_file> <mfr_ckpt>` | 1 つの CAD ファイルに対する MFR 推論（面ごとの特徴分類） |
| `embed` | `<cad_file> <embed_ckpt>` | 1 つの CAD ファイルの形状埋め込みベクトルを計算して出力します |
| `compare` | `<cad_file_1> <cad_file_2> <embed_ckpt>` | 2 つの CAD ファイル間のコサイン類似度 |
| `index-add` | `<cad_file> <embed_ckpt> [--index <path>]` | インデックスを開き（なければ作成し）、ファイルを登録します。埋め込み中にサムネイルが描画され、そのパスと存在の有無が出力されます |
| `index-search` | `<cad_file> <K> <embed_ckpt> [--index <path>]` | 上位 K 件の類似**部品**。各ヒットの id、スコア、サムネイルのパスを出力します |
| `similar-assembly` | `<cad_file> <K> [<embed_ckpt>] [--index <path>]` | クエリとの類似度でアセンブリ全体をランク付けします。チェックポイントが必要なのは、クエリがまだインデックスに存在しない場合（その場合はその場で埋め込まれます）だけで、コーパス内のクエリは保存済みのベクトルを再利用します。インデックスに対する最初の検索では希少度の重みが構築され — 大きなコーパスでは数秒かかります — キャッシュされます |
| `index-info` | `[--index <path>]` | 既存のインデックスを開き（作成は決してせず、モデルも不要）、そのパス、次元、ファイル／ボディ／アセンブリ／単一部品の数を出力します |
| `index-close` | `[--index <path>]` | インデックスを開いてから閉じ、クローズを検証します。ファイルはディスク上に残されます |

チェックポイントはフルパスで渡します。1.2 ではチュートリアルの `packages/trained_ml_models/`（以下の `MODELS`）に、1.1 では `<HOOPS_AI_HOME>/packages/trained_ml_models/` にあります。`<mfr_ckpt>` には `ts3d_162k_mfr.ckpt`、`<embed_ckpt>` には `HOOPS_Embeddings_SIGNAL_v3.ckpt` を指定します。1.1 では `<embed_ckpt>` に `ts3d_2M_hoops_embeddings_SIGNAL-preview.ckpt` を指定します。以下の例は 1.2 のファイル名を使っています。

**Windows（PowerShell）**:

```powershell
$MODELS = "C:\SDK\HOOPS_AI\V1.2\HOOPS-AI-tutorials\packages\trained_ml_models"   # 1.1: "$env:HOOPS_AI_HOME\packages\trained_ml_models"
bin\win64\test_client.exe mfr          "<cad_file>" "$MODELS\ts3d_162k_mfr.ckpt"
bin\win64\test_client.exe index-add    "<cad_file>" "$MODELS\HOOPS_Embeddings_SIGNAL_v3.ckpt" --index C:\temp\my-index
bin\win64\test_client.exe index-search "<cad_file>" 5 "$MODELS\HOOPS_Embeddings_SIGNAL_v3.ckpt" --index C:\temp\my-index
bin\win64\test_client.exe index-info   --index C:\temp\my-index
```

**Linux**:

```bash
MODELS=/path/to/HOOPS_AI/V1.2/HOOPS-AI-tutorials/packages/trained_ml_models   # 1.1: "$HOOPS_AI_HOME/packages/trained_ml_models"
./bin/linux64/test_client mfr          ./sample.step "$MODELS/ts3d_162k_mfr.ckpt"
./bin/linux64/test_client index-add    ./sample.step "$MODELS/HOOPS_Embeddings_SIGNAL_v3.ckpt" --index /tmp/my-index
./bin/linux64/test_client index-search ./sample.step 5 "$MODELS/HOOPS_Embeddings_SIGNAL_v3.ckpt" --index /tmp/my-index
./bin/linux64/test_client index-info   --index /tmp/my-index
```

### インデックスの保存方法

**インデックスの場所と名前はクライアントが所有し、ブリッジに既定値はありません。** 渡したパスは*ベースパス*として扱われます。末尾の `.faiss` 拡張子は取り除かれ、それ以外はそのまま使われます。ベース `<dir>/<name>` が与えられると、ブリッジは次を維持します。

```text
<dir>/<name>.faiss     FAISS vectors
<dir>/<name>.meta      per-record metadata
<dir>/<name>/          per-index folder holding the thumbnails hoops_ai renders during embedding,
                       laid out as <parent folder of the CAD file>/<file stem>_white.png
                       (each with a sibling .scs)
```

保存はアトミックです（一時的なベースに書き込んでから名前を変更します）。複数のインデックスがディスク上で共存でき、`HoopsAI_OpenIndex` がそのうちの 1 つを現在のものにします。インデックスの次元は埋め込みモデルから得られるため、新しいインデックスを作成する前にモデルを読み込んでください。`--index` を省略すると、`test_client` は実行ファイルの隣のベース `my_index` にフォールバックします — これは**サンプル側の利便性のためだけ**のものです。

ヒットのサムネイルは、自分でパスを組み立てるのではなく `HoopsAI_GetPartThumbnailPath` で解決してください。これは部品のメタデータに記録されたパスを優先し、古いフラットな `<stem>.png` という名前にもフォールバックするため、以前のバージョンや HOOPS_AI-WebAPI で作成されたインデックスでも解決できます。

インデックスを削除するには、まず `index-close` を実行し、その後 `<name>.faiss`、`<name>.meta`、および `<name>/` フォルダーを自分で削除してください。ブリッジはインデックスファイルを決して削除しません — そして、インデックスがまだ開いている間に削除すると、次の登録時の保存でそれらが再作成されます。

## 再配布パッケージの準備

これは、パートナーが自社製品 — このブリッジの上に構築したアプリケーション — を、HOOPS AI がインストールされていないエンドユーザーに出荷するシナリオです。

1. ビルドします（上記）。
2. 実際に使用する機能がインポートする Python モジュールを**トレースします**（`tools/trace_modules.py`）。
3. トレース結果、ビルド成果物、チェックポイント、README から、ステージングディレクトリを**組み立てます**（`tools/build_redist_package.ps1`／`.sh`）。
4. そのディレクトリを別のマシンにコピーし、そこで検証します。

**ZIP 化は意図的に含めていません。** このリポジトリが生成するのはブリッジとテストクライアントだけで、実際のアプリケーションは生成しません。そのため ZIP は、製品そのものをパッケージ化するときに、アプリと一緒に一度だけ作成すべきです。

### ステップ 1: 実際に使用するモジュールをトレースする

どのモジュールが必要かは、どの機能を使うかに完全に依存します。静的なメタデータ（`Requires-Dist` など）は**過大に見積もります**。実行時には無関係なパッケージ、たとえば学習でしか使われない `scikit-learn` などを取り込んでしまうためです。信頼できる方法は、機能を実際に実行して `sys.modules` の差分を取ることです。

**Windows（PowerShell）**:

```powershell
$env:HOOPS_AI_HOME = "C:\SDK\HOOPS_AI\V1.2"
$MODELS = "C:\SDK\HOOPS_AI\V1.2\HOOPS-AI-tutorials\packages\trained_ml_models"   # 1.1: "$env:HOOPS_AI_HOME\packages\trained_ml_models"
$env:HOOPS_AI_LICENSE = '...'   # single quotes: the key may contain '$'

python tools\trace_modules.py `
    --cad-file .\sample.step `
    --mfr-ckpt "$MODELS\ts3d_162k_mfr.ckpt" `
    --embed-ckpt "$MODELS\HOOPS_Embeddings_SIGNAL_v3.ckpt" `
    --out C:\temp\used_top_level_modules.txt
```

**Linux**:

```bash
export HOOPS_AI_HOME=/path/to/HOOPS_AI/V1.2
MODELS=/path/to/HOOPS_AI/V1.2/HOOPS-AI-tutorials/packages/trained_ml_models   # 1.1: "$HOOPS_AI_HOME/packages/trained_ml_models"
export HOOPS_AI_LICENSE='...'
export DISPLAY=:99   # headless only

python3 tools/trace_modules.py \
    --cad-file ./sample.step \
    --mfr-ckpt "$MODELS/ts3d_162k_mfr.ckpt" \
    --embed-ckpt "$MODELS/HOOPS_Embeddings_SIGNAL_v3.ckpt" \
    --out /tmp/used_top_level_modules.txt
```

`trace_modules.py` は素の Python スクリプトなので、（ブリッジとは異なり）ライセンスを `HOOPS_AI_LICENSE` から自身で読み取り、`site-packages` を `HOOPS_AI_HOME` から導出します。

その `run_traced_workload()` は、MFR、形状埋め込み、類似部品のインデックス作成（`FaissVectorStore`）、サムネイル生成を実行します。**製品が異なる機能セットを使う場合は、実行前にその関数を合わせて編集してください — そして機能セットが変わるたびにトレースを再実行してください。**

### ステップ 2: ステージングディレクトリを組み立てる

**Windows（PowerShell）**:

```powershell
$env:HOOPS_AI_HOME = "C:\SDK\HOOPS_AI\V1.2"
$MODELS = "C:\SDK\HOOPS_AI\V1.2\HOOPS-AI-tutorials\packages\trained_ml_models"   # 1.1: "$env:HOOPS_AI_HOME\packages\trained_ml_models"

.\tools\build_redist_package.ps1 `
    -ModulesFile C:\temp\used_top_level_modules.txt `
    -Ckpt "$MODELS\ts3d_162k_mfr.ckpt", "$MODELS\HOOPS_Embeddings_SIGNAL_v3.ckpt" `
    -Sample C:\temp\sample.step `
    -OutDir C:\temp\output_dir
```

**Linux**:

```bash
export HOOPS_AI_HOME=/path/to/HOOPS_AI/V1.2
MODELS=/path/to/HOOPS_AI/V1.2/HOOPS-AI-tutorials/packages/trained_ml_models   # 1.1: "$HOOPS_AI_HOME/packages/trained_ml_models"

./tools/build_redist_package.sh \
    --modules-file /tmp/used_top_level_modules.txt \
    --ckpt "$MODELS/ts3d_162k_mfr.ckpt" \
    --ckpt "$MODELS/HOOPS_Embeddings_SIGNAL_v3.ckpt" \
    --sample ./sample.step \
    --out-dir /tmp/output_dir
```

どちらのスクリプトも、ビルド成果物、トレースで得られた `site-packages` のサブセット（`.venv` として同梱）、指定したチェックポイントとサンプル、そして `tools/redist_README.md.example`（`README.md` としてコピー）を、`<out dir>/redist_package/` に集めます。出荷前に、その README に製品名とサポート窓口を追記してください。

また両スクリプトは `THIRD_PARTY_MANIFEST.txt` を生成します。これは同梱される各パッケージを **TechSoft3D**（再配布は個別に確認が必要です — 後述の*ライセンスと再配布の権利*を参照）または **ThirdParty**（OSS など）のいずれかとして列挙するため、HOOPS AI 本体とその依存関係を区別できます。

> **ディスク容量に注意**: ステージングディレクトリは数 GB になります。まず出力先の空き容量を確認してください。

### ステップ 3: 別のマシンで検証する

`redist_package/` をコピーします — 単純なフォルダーのコピーでも、転送のためだけの使い捨ての ZIP でもかまいません。いずれにせよ、これは最終的な配布成果物ではありません。続いてそこに `cd` し、製品が使う機能を実行します。パッケージ内ではバイナリが `bin/win64/` や `bin/linux64/` ではなく `bin/` の直下に置かれる点に注意してください。

**Windows（cmd.exe）** — PowerShell では、先頭に `.\` を付けて exe を呼び出します。

```bat
cd redist_package
bin\test_client.exe mfr   samples\<sample>.step models\ts3d_162k_mfr.ckpt
bin\test_client.exe embed samples\<sample>.step models\HOOPS_Embeddings_SIGNAL_v3.ckpt
```

**Linux**:

```bash
cd redist_package
export DISPLAY=:99      # headless only; Xvfb must already be running
./bin/test_client mfr   samples/<sample>.step models/ts3d_162k_mfr.ckpt
./bin/test_client embed samples/<sample>.step models/HOOPS_Embeddings_SIGNAL_v3.ckpt
```

ここでは `HOOPS_AI_HOME` を設定する**必要はありません**。同梱された `site-packages` が `bin/` の隣に `.venv` として置かれ、クライアントが自身の場所を基準に自動検出します。ブリッジライブラリは実行ファイルの隣にあり — Linux では `$ORIGIN` rpath 経由で見つかるため、`LD_LIBRARY_PATH` は不要です。起動用のラッパーも必要ありません。

`[OK] HOOPS AI License: Valid` に続いて推論の出力が表示されれば、パッケージは正常です。

> **実行前に `redist_package` に `cd` してください。** MFR が内部で使用する `GraphNodeClassification` は、`ml_metrics/` などの出力をカレントディレクトリに書き込みます。

対象マシンに事前に必要なもの:

- 同じ CPU アーキテクチャ。
- **Python 3.12 ランタイム** — `python312.dll`／`libpython3.12.so.1.0` は同梱されていません。Windows では、python.org のインストーラーでインストールして PEP 514 レジストリに登録させ、ブリッジが自動的に見つけられるようにします。
- ヘッドレスの Linux では、OS パッケージとしてインストールした Xvfb と OpenGL のパッケージ。
- GPU 推論には、マシンの CUDA バージョンに合った `torch` ビルド。このリポジトリが検証しているのは CPU のみです。

> `test_client` は、パッケージを組み立てる人のための検証用ハーネスであり、エンドユーザーが実行することを意図したものではありません。実際の製品では、自社アプリケーションの UI に置き換わります。

### サイズの目安

MFR ＋ 形状埋め込み、`hoops_ai` 1.1.0、CPU 版 `torch` で計測しました。トレースの結果はおよそ 70〜85 個のトップレベルパッケージで、実行ごとに多少変動します。

| | Windows | Linux |
|---|---|---|
| ステージングディレクトリ | ≈2.6 GB | ≈6.0 GB |
| 同じ内容を ZIP 圧縮したもの | ≈1 GB | ≈2 GB |

`hoops_exchange`、`hoops_converter`、`torch` が大半を占め、続いて `scipy`、`pyarrow`、`sympy`、`pandas` が大きく、機能セットを絞っても、この 3 大パッケージのいずれかが不要にならない限りほとんど変わりません。Linux は Windows のおよそ 2 倍のサイズですが — これは CUDA のせいではなく（これは CPU 版の `torch` です）、HOOPS のネイティブライブラリが Linux ではより大きいためです。Linux 製品のダウンロードサイズを見積もる際はこれを考慮してください。

### パッケージの入手

ここでのアプローチは、動作確認済みの開発用 venv から、トレースされたパッケージをそのままコピーします。OSS の依存関係については `pip download` も代替手段になりますが、HOOPS AI 本体（`hoops_ai`、`hoops_exchange`、`hoops_converter` など）は Tech Soft 3D の配布チャネルからのみ入手できるため、すでに検証済みの venv からコピーするのが通常は最も確実な方法です。依存関係のライセンスは
[Acknowledgments page](https://docs.techsoft3d.com/hoops/ai/resources/Acknowledgments.html) に記載されています。各パッケージが LICENSE ファイルの同梱を必要とするかどうかを確認してください。

## 実装メモ

- **類似部品検索は、高レベルの `CADSearch` ではなく低レベルの `FaissVectorStore` を使用します**。これは公式の
  [Similarity Search Workflow](https://docs.techsoft3d.com/hoops/ai/programming_guide/embeddings-production.html)
  （"Using a Custom Vector Store"）に従ったものです。これにより、クライアントは複数のインデックスをディスク上に保持し、現在のインデックスを切り替えられます。
- **2 つの埋め込み経路は意図的な設計です。** `embed_shape()` は、**ボディごとに 1 つの `Embedding` オブジェクトのリスト**を返します — 部品は必ずしも単一のボディとは限らず、単一の `Embedding` を前提として `.values` を読むと `AttributeError: 'list' object has no attribute 'values'` が発生します。ブリッジはこれを 2 通りに使い分けます。
  - **平均化した単一ベクトル** — `HoopsAI_ComputeEmbedding`／`HoopsAI_CompareEmbeddings` は、各ボディのベクトルを L2 正規化し、それらを平均して、**ファイルごとに 1 つのベクトル**に再正規化します（`src/hoops_ai_bridge.cpp` の `ComputeEmbeddingVector`）。1 対 1 の比較には単純ですが、どの部品がいくつ存在するかという情報を失う代償があります。
  - **ボディ単位のインデックス** — `HoopsAI_AddCADToIndex`／`HoopsAI_AddCADFolderToIndex` は `embed_shape_batch()` を呼び出し、**ボディごとに 1 行**を保存します（同じファイルの行はそのパスを id として共有します）。正規化はしますが平均化はしません。このボディ単位のレイアウトが、きめ細かい類似部品検索とアセンブリ間検索の両方を 1 つのインデックスで可能にします。
- **アセンブリ検索はボディ単位のインデックス上で動作します**。そのため、`HoopsAI_SearchSimilarAssembly` を呼び出す前に、バッチ追加関数でインデックスを構築してください。
- **バッチのワーカー数。** `HoopsAI_AddCADFolderToIndex` では、`numWorkers <= 0` にすると**ブリッジ**が上限付きのワーカー数を選びます。これが推奨の既定です。これは意図的に `hoops_ai` の全論理コア自動検出には委ねていません。生成される各ワーカーは埋め込みモデルの**自分専用の**コピーに加えて、埋め込み対象ファイルのワーキングセットを保持するため、ピーク RSS はワーカー数にほぼ比例して増加します。ブリッジが `embed_shape_batch` 呼び出しの間だけ各ワーカーの intra-op スレッドを 1 本に固定するようになって以降（後述の*ワーカーごとの intra-op スレッド*を参照）、以前はスループットをコア数よりかなり下で頭打ちにしていたコアあたりのスレッド競合がなくなり、再計測したスループットは論理コア数まで伸びるようになりました。AWS `g6.8xlarge`（物理 16／論理 32、121 GB）で 10,715 個の TMCAD ファイルを埋め込んだところ、32 ワーカーが **1,504.2 s** で最速となり — 上限なしの最速（12 ワーカー、3,377.6 s）に対して **2.25 倍**の高速化で、ピーク RSS はほぼ同じでした。したがって、最初の制約はもはや CPU ではなく、**RAM** です。

  そのため、ブリッジは現在、`min(logicalCores, memoryCap)` を既定とし、これは `hoops_ai_qt_sandbox` デスクトップアプリの Pass 1 と同じ考え方です。ここで
  `memoryCap = max(1, floor((availablePhysRAM − totalPhysRAM × 10%) / perWorkerFootprint))` です。10% の予約は、`hoops_ai` 自身の `min_available_ram_percent` の既定値を反映したものです。ワーカーあたりのフットプリントの既定は 768 MB（`HOOPS_AI_MODEL_FOOTPRINT_MB`）、`HOOPS_AI_MIN_FILES_PARALLEL`（既定 32）は小さなバッチを単一ワーカーに保ち、`HOOPS_AI_MAX_WORKERS` は明示的に設定した場合にのみ任意の上限（ハードキャップ）を課します（既定の上限はもうありません）。メモリの値は `GlobalMemoryStatusEx`（Windows）または `/proc/meminfo`（Linux）から取得します。どちらも読めない場合は、論理コア数だけが結果を制限します。（以前、intra-op の上限を入れる前は、曲線はもっと低いところで頂点に達していました — `parts500` は 12 ワーカーで最速、AWS の実行は 16/20/24 と増やすにつれて RSS が ~37 GB に近づきながら遅くなっていました — が、これは上限なしのときの挙動であり、現在は当てはまりません。）ワーカー数とスレッドの詳細な計測は
  [GPU vs CPU for the HOOPS AI Embeddings Pipeline](https://forum.techsoft3d.com/t/gpu-vs-cpu-for-the-hoops-ai-embeddings-pipeline-the-numbers-and-a-2-25x-indexing-fix/5253) にあります。
- **ワーカーごとの intra-op スレッド。** 各 `embed_shape_batch` 呼び出しの間だけ、ブリッジは生成されるワーカーの数値計算ライブラリの intra-op スレッド数を `OMP_NUM_THREADS`、`MKL_NUM_THREADS`、`OPENBLAS_NUM_THREADS`、`NUMEXPR_NUM_THREADS`、`VECLIB_MAXIMUM_THREADS` で固定し、その後に以前の環境を復元します。これがないと、各ワーカーは BLAS/OpenMP にコアごとに 1 スレッドを起動させるため、ワーカーが多いと `workers x cores` 個のスレッドが同じコアを奪い合います。`HOOPS_AI_INTRAOP_THREADS` で実行時に調整できます。未設定または無効な場合は `1`（既定で上限あり）、`0` は上限を無効化（従来の挙動。A/B テスト用）、正の `N` は `N` スレッドに固定します。このブリッジを通じて `hoops_ai_qt_sandbox` から計測したところ（14 コアの i9-13900H、500 ファイル、14 ワーカー）、単一スレッドの上限は Pass 1 の実時間をおよそ 7-10 % 短縮しました（同日の A/B: 439 s -> 407 s）。この上限は `embed_shape_batch` 呼び出しに限定されるため、ホスト自身の FAISS/numpy 検索やシェイプマップ処理は上限なしのままです。効果はワーカー数が多いほど大きくなります。AWS `g6.8xlarge`（物理 16／論理 32、121 GB、10,715 個の TMCAD ファイル）では、この上限によりスループットが論理コア数まで伸び続け — 32 ワーカーは 1,504.2 s で完了し、上限なしの最速（12 ワーカー）の 3,377.6 s に対して **2.25×** の高速化となりました — 一方、上限がないと ~12 を超えてワーカーを増やしても遅くなるだけでした。
- **ファイルごとの時間予算。** `HoopsAI_AddCADFolderToIndex` は `timeLimitSeconds` 引数を受け取り、これはファイルごとのサイズ別上限（`time_limit_small/medium/large`。`<= 0` は `hoops_ai` の 120 s の既定値を維持）として `embed_shape_batch` に渡されます。予算を超えた重いアセンブリは *Timeout* として破棄され、`outFailedPaths` に返されます。これにより**2 パスの追加**が可能になります。パス 1 ではフォルダー全体を既定の予算で埋め込み（多数の軽いファイルが成功します）、パス 2 では失敗したパスだけを、より大きな `timeLimitSeconds` と小さな `numWorkers` で再追加します（1 つの重いファイルはワーカーでは高速化されず、ファイル間の並列化だけが効きます）。`time_limit_overall` は、バッチ全体への上限を課さないよう、意図的に設定していません。関連して注意すべき挙動が 2 つあります。
  - **`hoops_ai` 自身による Heavy ファイルの扱い。** `hoops_ai` は既定で総メモリの 10 % を予約し（`min_available_ram_percent = 10`）、空きメモリがそれを下回るとワーカーを再起動します。2 回以上の再起動を引き起こしたファイルは Heavy と判定され、`time_limit_large` の 2 倍で単一ワーカーで再試行されます。
    [embed_shape_batch Specifications Guide](https://forum.techsoft3d.com/t/embed-shape-batch-specifications-guide/5153) を参照してください。
  - **`numWorkers = 1` では `timeLimitSeconds` が強制されません。** このブリッジを通じて計測したところ、単一ワーカーのバッチは、120 s の予算にもかかわらず 1 つのファイルを 1,771 s かけて完了まで実行しました — ファイルごとの時間制限が発動しなかったのです。したがって、パス 2 を単一ワーカーで実行する場合は、ファイルが制限で打ち切られずに完了まで実行される前提で考えてください。
- **進捗コールバック。** `HoopsAI_SetProgressCallback` は、`embed_shape_batch` の tqdm の進捗を `(phase, done, total, errors, heavy)` としてホストに通知します。phase 0 はメインのエンコード（1.1 では "Computing embeddings"、1.2 では "Encoding CAD packs/data"）、phase 1 は単一ワーカーでのやり直し（1.1 では "Heavy Files"、1.2 では 2 本目の "Encoding CAD"）、phase 2（hoops_ai 1.2 以降）はすべてのエンコードが終わってからまとめて実行される推論（"Embedding bodies"）です。推論は全体時間の約 30 % を占めます（10,897 ファイルで 14 分）。phase 2 の `done`／`total` はファイル数ではなく推論バッチ数で、`errors`／`heavy` は -1 です。phase 2 を知らない古いホストでは、未知の phase として扱われます。詳しくは `include/hoops_ai_bridge.h` のコメントを参照してください。
- **モデルの読み込みはキャッシュされます。** `HoopsAI_LoadMFRModel`／`HoopsAI_LoadEmbeddingsModel` は、最初の呼び出しでモデルを構築して `load_from_checkpoint` を実行し、その後はプロセスの存続期間を通じて再利用します。
- **最初のインポートは遅いです。** PyTorch の読み込みには時間がかかります。UI をブロックしないよう、ワーカースレッドで実行してください。
- **すべては直列化されます。** すべての公開関数はプロセス全体のロックと GIL で保護されるため、複数のウィンドウやドキュメントからの同時呼び出しは、並列に実行されるのではなくキューに入ります。サムネイルの描画は部品ごとに数秒かかることがあるため、追加と検索は UI スレッドの外で行ってください。
- **デスクトップ PC でのバッチ実行。** ワークステーションでは、サーバーよりも重要になる点が 2 つあります。1 つ目は、Windows 11 の電力スロットリング（EcoQoS）です。ホストアプリケーションのウィンドウが隠れていたり最小化されていたりすると、Windows はワーカープロセスを効率コア（E コア）にスケジュールすることがあり、バッチが大幅に遅くなります — `hoops_ai_qt_sandbox` では、ウィンドウを最小化すると同じバッチが約 60 % 遅くなりました。ウィンドウを前面に保つか、大きなバッチは専用のマシンで実行してください。2 つ目は、**最初の制約はコアではなくメモリ**だという点です。インデックスの構築はマシン上のほかのすべてと競合するため、バッチ実行中に同じ PC でほかの重い作業を行うと、`hoops_ai` が RAM の予約を越えてワーカーを再起動しやすくなります。32 GB のノート PC では、メモリの上限はおよそ 20 ワーカーに落ち着き、マシンをおよそ 83〜86 % の CPU 使用率で動かします。

### 既知の制限

- 平均化した 1 対 1 の経路は、マルチボディ部品では情報が失われます。厳密なマルチボディまたはアセンブリの比較には、代わりにボディ単位のインデックスと `HoopsAI_SearchSimilarAssembly` を使ってください。
- `AssemblyMatcher` は埋め込まれたチュートリアルソース（パターン B）であり、上流と手作業で再同期する必要があります。また、暫定的な回避策として、上流で公開アクセサが提供されるまでの間、`CADSearch` のプライベートな内部（`_shape_model`、`_get_shape_embedding_batch()`）を読み取っています。
- チェックポイントは一度読み込むと差し替えられません。切り替えには `HoopsAI_Shutdown` とプロセスの再起動が必要です。
- GPU 推論は未検証です。

## 製品化に向けたメモ

`include/hoops_ai_bridge.h` にも同じ警告が記載されていますが、繰り返す価値があります。公開される関数は、製品の公開 API やエンドユーザー向けのプラグインインターフェイスになることを**意図していません**。これを基盤に構築するアプリケーション層は、少なくとも次を行うべきです。

- 任意のパスを受け付ける実行時パラメータとして公開するのではなく、ビルド時またはインストール時にチェックポイントのパスを固定して同梱する。
- 生の MFR ラベル ID を、エンドユーザーに何かを表示する前に、自社のビジネスロジックで解釈する（"chamfer"、"hole" など）。
- 公開関数を、HOOPS AI の内部概念ではなく、自社製品の機能に合わせて命名し形づくる。

## ライセンスと再配布の権利

このリポジトリのコードは [MIT License](LICENSE) の下で公開されています。これが対象とするのは**このリポジトリ自身のソースのみ**です — Tech Soft 3D のパッケージ（`hoops_ai`、`hoops_exchange` など）、学習済みチェックポイント、および埋め込むライセンスキーは、ここでの MIT License ではなく、Tech Soft 3D との各自の契約によって規定されます。

ここまでの内容はすべて、技術的に何が動作するかに関するものです。**それを出荷してよいかどうかは別の問題です。** Tech Soft 3D のパッケージ（`hoops_ai`、`hoops_exchange`、`hoops_converter`、`hoops_web_viewer` など）、学習済みチェックポイント、またはバイナリに埋め込んだライセンスキーをエンドユーザーに配布してよいか — そしてどのような条件で配布できるか — は、貴社と Tech Soft 3D との間の **TPA（Technology Partner Agreement）** の条項によって決まり、国や契約によって異なる場合があります。

このリポジトリを答えとして扱わないでください。自社のライセンス窓口および Tech Soft 3D に確認してください。ここでの検証が示すのは、これが技術的に動作することだけであり、それが許可されていることではありません。
