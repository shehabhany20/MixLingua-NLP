# MixLingua | Option 1
Arabic–English language identification, spelling normalization and three-class sentiment.

## تشغيل الواجهة
افتح MixLingua_Run.ipynb في Google Colab واضغط Run all. ارفع MixLingua_Full.zip من غير فك الضغط، وبعدها اضغط Launch MixLingua. الرابط مؤقت ومرتبط بالجلسة. أول استخدام لـ mBERT يحتاج إنترنت لتحميل الموديل الأساسي. اختار Scratch Transformer لو محتاج تشغّل موديل واحد بدون تحميل الأوزان الأساسية.

على Windows فك الضغط وافتح start.bat مع وجود Python 3.12 على PATH وإنترنت لتثبيت المكتبات. لو المتصفح ما فتحش، افتح رابط localhost الظاهر في الشاشة. لإيقاف السيرفر اضغط Ctrl+C.

## إعادة التدريب والتقييم
1. افتح https://colab.research.google.com واختر File → Upload notebook وارفع MixLingua_Colab.ipynb.
2. شغّل أول خلية. لما يطلب ملف، ارفع MixLingua_Full.zip نفسه من غير فك الضغط. احتفظ بالاسم الأصلي للمجلد داخل الملف.
3. Demo يقرأ التجربة المحفوظة. Train يعيد التدريب على نفس العينة. Full يستخدم كل البيانات النظيفة ما عدا عينة الفريق. ابدأ جلسة جديدة عند تغيير الوضع. يفضّل T4 للتدريب.
4. اختار Runtime → Run all. أول تشغيل يحتاج إنترنت لتنزيل بيانات GitHub وأوزان mBERT العامة (حوالي 682 MiB). آخر خلية تنزّل نسخة من النتائج. احفظ النوتبوك بعد ظهور المخرجات.
5. في خلية Live demo غيّر الجملة وشغّل الخلية. لو الجملة طويلة قسّمها. النتائج احتمالية وقد تكون خاطئة، خصوصًا للنصوص المكتوبة كلها بالفرانكو.
6. التقرير والعرض بيوصفوا التشغيل المرفق. عند إعادة التدريب استبدل الأرقام والرسوم بالأرقام الجديدة. أضف أسماء أعضاء الفريق ومساهماتهم ونتائج الوسم اليدوي قبل التسليم.

## Reproduce from a terminal
Use Python 3.12 in a clean virtual environment. Run these commands inside the extracted MixLingua folder. Keep runs/ unchanged as the reference. On Windows use PowerShell and set $env:RUN="replication" instead of export.

    python -m pip install -r requirements.txt
    export RUN=replication
    python explore.py
    python cache.py
    python train.py
    python evaluate.py
    python test_project.py
    python probes.py

For the expanded experiment also set FULL=1 before the first command, with a fresh RUN folder. Never reuse caches across data or tokenizer changes. Set MBERT to a local copy of google-bert/bert-base-multilingual-cased if offline. Source CSVs can be placed in data/ using the exact filenames and SHA-256 hashes in corpus.py. The package omits bulk source CSVs, frozen features and the original mBERT weights. Diagnostic CSVs contain public text excerpts. Keep them within the coursework and follow dataset terms.

CPU reference used Python 3.12, PyTorch 2.16.0+cpu, transformers 4.57.3, tokenizers 0.22.2, numpy 2.3.5, pandas 2.2.3, scikit-learn 1.8.0 and matplotlib 3.10.8. The joint CPU runs used four PyTorch threads, other training used three. GPU kernels, thread counts and package versions can change the last digits and checkpoint selection. Seed 42 controls sampling and training. Keep one split across trials. The reference is a sampled study, not a full-corpus leaderboard score.

## Streamlit application
Run python -m streamlit run app.py from the extracted MixLingua folder after installing requirements.txt. Open the local address shown in the terminal. Run python test_streamlit.py for a UI smoke test with the real checkpoints.

Choose one model or Compare all three. Enter a short message or use a preset. Click Analyze message to see spelling normalization, class scores, language tags and a word alignment table. Download results as JSON. The app uses a cached Analyzer and serializes access across sessions. Text is processed on the machine hosting Streamlit. Use non-sensitive examples. Treat scores as model estimates, particularly on Franco. No new training is required.

To use retrained checkpoints set RUN to the new results directory before starting Streamlit from the terminal. Keep selection.json and the filenames it references together. Only load weights you trust.

## Independent annotation protocol
The 30 messages in annotation.csv are blind extracts from the public HaifaCLG/Arabizi set. They are excluded from fitted and test splits. They already have source annotations, so disclose that these are independent re-annotations. If the instructor requires newly collected posts, collect a separate consent-appropriate public sample and document its provenance. Do not copy original tags.

- Two team members independently open UTF-8 CSV copies as text. Keep message, index and token unchanged. Group rows by message. Read each message before labeling. Resolve disagreements with a third reviewer, retaining original copies and a decision log.
- AR means Arabic including dialect and Romanized Arabic. EN means an English word, including a clearly English item in Arabic letters. OTHER covers names, other languages, emoji, standalone numbers, punctuation and unresolved language. Use context for ambiguous Roman words. Digits inside 7aga do not make it a number.
- In normalized, supply one intended spelling per token. Render Franco in Arabic, normalize repeated letters where appropriate and convert clear English loans to English. Copy correct words unchanged. Do not translate whole sentences, remove negation or insert new rows.
- On the first row of each message put positive, negative or neutral in sentiment. Use the author's intended stance. Use neutral for factual messages, balanced views or unresolved polarity. Leave remaining sentiment cells blank. Save the consensus as completed.csv. Run section 8 or python annotate.py. Report support, macro-F1 and normalization accuracy separately from public test scores. Include these results and your process in the final report.
- Treat personal information carefully. Do not publish user handles or unredacted rows. A CSV containing social text should be imported as plain text to avoid spreadsheet formula interpretation.

## What to defend
- ليه عندنا مهمتين؟ كل كلمة ليها لغة، لكن الجملة كلها ليها رأي واحد. التطبيع خطوة مستقلة بقاموس محدود.
- ليه بنستخدم أول WordPiece؟ عشان كلمة زي gamda ما تتحسبش مرتين في التقييم لمجرد إن التوكنيزر قسمها.
- إزاي دربنا موديل مشترك من غير ما كل جملة يكون لها النوعين من الوسوم؟ كل دفعة بتحدّث الرأس المناسب والجزء المشترك بس.
- ليه Macro-F1؟ بيدي نفس الوزن لكل فئة، حتى لو الإيجابي أقل من المحايد. بنختار الأوزان على validation وبنقيس على test.
- إيه الفرق بين إخفاء الـpadding والـcausal mask؟ الأول بيمنع الانتباه للحشو والثاني بيخفي الكلمات اللاحقة في انتباه الديكودر الذاتي. الـcross-attention شايف المصدر كله.
- راجع أخطاء Franco والانتقال بين اللغات، واعرض مثال نجح وآخر فشل. ماتعممش من لهجة فيها أمثلة قليلة.

## Sources and AI disclosure
- Shehadi & Wintner (2022), Identifying Code-switching in Arabizi. https://aclanthology.org/2022.wanlp-1.18/ · https://github.com/HaifaCLG/Arabizi
- Abu Farha & Magdy (2020), From Arabic Sentiment Analysis to Sarcasm Detection. https://aclanthology.org/2020.osact-1.5/ · https://github.com/iabufarha/ArSarcasm
- Vaswani et al. (2017), Attention Is All You Need. https://arxiv.org/abs/1706.03762
- Devlin et al. (2019), BERT. https://aclanthology.org/N19-1423/ · https://huggingface.co/google-bert/bert-base-multilingual-cased
- Hu et al. (2022), LoRA. https://arxiv.org/abs/2106.09685
- PyTorch, Hugging Face Transformers, scikit-learn, pandas, NumPy and Matplotlib. See requirements.txt.
- OpenAI. ChatGPT, 18 December 2026, https://chatgpt.com/. AI assistance covered code, data processing, experiments, analysis, report drafting and demonstration materials. This disclosure must stay in the submission. Each student should verify the work, document their own experiments and be prepared to explain the implementation. No student annotations or authorship claims are supplied.
