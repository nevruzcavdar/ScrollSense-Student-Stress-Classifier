"""Bilingual (EN / TR) UI strings for ScrollSense: Student Stress Classifier."""

TRANSLATIONS = {
    "EN": {
        "title_suffix": "Student Stress Classifier",
        "subtitle": (
            "An interactive data science workflow exploring how daily social media "
            "habits, sleep and lifestyle factors relate to student stress levels."
        ),
        "sidebar_header": "Model summary",
        "sidebar_badge": "Leakage-free",
        "sidebar_algo_label": "**Algorithm:** Random Forest Classifier",
        "sidebar_split_label": "**Split:** 80% train / 20% test (`random_state=42`)",
        "sidebar_acc": "Test accuracy",
        "sidebar_err": "Test error rate",
        "sidebar_caption": (
            "All preprocessing steps are fitted on the training set only inside a "
            "scikit-learn Pipeline to prevent data leakage."
        ),
        "tabs": [
            ":material/dataset: Data overview",
            ":material/bar_chart: Data visualization",
            ":material/tune: Data pre-processing",
            ":material/star: Feature importance",
            ":material/model_training: Classification model",
            ":material/online_prediction: Make a prediction",
        ],
        # Tab 1
        "t1_problem_header": "Problem statement and relevance",
        "t1_problem_body": (
            "Excessive social media use, frequent phone checking, and sleep disruption "
            "have become central challenges for student digital wellbeing. Predicting a "
            "student's **stress level** (`Low`, `Medium`, `High`, `Very High`) from "
            "daily screen habits and lifestyle routines helps university counseling "
            "centers, educators, and digital wellbeing tools identify high-risk patterns "
            "early and encourage healthier screen-life balance."
        ),
        "t1_dataset_card": (
            "**Dataset:** Student Social Media and Mental Health Impact  \n"
            "**Source:** [GitHub — End-to-End ML Pipeline for Behavioral Health]"
            "({url})  \n"
            "**Unit of observation:** Each row represents **one student** with their "
            "demographics, daily social media usage, lifestyle habits, and self-reported "
            "stress level."
        ),
        "kpi_rows": "Total rows",
        "kpi_rows_delta": "Student records",
        "kpi_cols": "Total columns",
        "kpi_cols_delta": "12 predictors · 1 target",
        "kpi_feats": "Predictive features",
        "kpi_feats_delta": "7 numeric · 5 categorical",
        "kpi_classes": "Target classes",
        "kpi_classes_delta": "Low to Very High",
        "t1_preview": "Dataset preview",
        "t1_schema": "Column types and missing values",
        "t1_dist": "Target class distribution (Stress_Level)",
        "t1_dist_chart_title": "Distribution of stress level classes",
        "t1_dist_xlabel": "Stress level",
        "t1_dist_ylabel": "Number of students",
        "t1_stats": "Summary statistics (numeric variables)",
        "role_target": "Target",
        "role_predictor": "Predictor",
        "schema_cols": ["Column", "Role", "Data type", "Unique values", "Missing"],
        # Tab 2
        "t2_header": "Exploratory visualizations",
        "t2_intro": (
            "Select variables below to explore how daily digital habits and lifestyle "
            "metrics differ across the four `Stress_Level` classes."
        ),
        "t2_interp_title": "##### :material/insights: Interpretation",
        "t2_c1_title": "#### 1. Scatter plot: two numeric variables by stress level",
        "t2_c1_x": "X-axis variable",
        "t2_c1_y": "Y-axis variable",
        "t2_c1_sample": "1,200-row sample",
        "t2_c1_interp": (
            "**What this chart shows:** Each point represents a student, colored by "
            "their stress level.\n\n"
            "**Observation:** Students with higher daily social media usage and fewer "
            "hours of sleep cluster strongly in the `High` and `Very High` stress "
            "classes, while `Low` stress students concentrate in lower-usage, "
            "higher-sleep regions.\n\n"
            "**Meaning for classification:** Because the classes form visible diagonal "
            "bands with some overlap in the middle, non-linear decision boundaries "
            "(such as Random Forest) are well suited to separate them."
        ),
        "t2_c2_title": "#### 2. Box plot: comparing a numeric variable across stress classes",
        "t2_c2_var": "Variable to compare across stress classes",
        "t2_c2_chart": "{var} across stress classes",
        "t2_c2_interp": (
            "**What this chart shows:** The median, interquartile range (IQR), and "
            "outliers of the selected variable for each stress group.\n\n"
            "**Observation:** For `Daily_Unlocks`, the median rises steadily from "
            "`Low` (~115 unlocks/day) to `Very High` (~210 unlocks/day) with clear "
            "separation between the `Low` and `Very High` interquartile ranges.\n\n"
            "**Meaning for classification:** Strong monotonic shifts across classes "
            "make this variable a high-signal predictor for classifying stress."
        ),
        "t2_c3_title": "#### 3. Histogram: distribution of a numeric variable",
        "t2_c3_var": "Variable for histogram",
        "t2_c3_chart": "Distribution of {var} by stress level",
        "t2_c3_ylabel": "Count",
        "t2_c3_interp": (
            "**What this chart shows:** The frequency distribution and smoothed density "
            "of the selected numeric feature split by stress class.\n\n"
            "**Observation:** `Mental_Health_Score` is roughly bell-shaped overall "
            "around 6.2, but its distribution shifts sharply leftward for `Very High` "
            "stress students and rightward for `Low` stress students.\n\n"
            "**Meaning for classification:** Distinct class peaks confirm that "
            "mental health and usage intensity carry complementary predictive signal."
        ),
        # Tab 3
        "t3_header": "Pre-processing steps and data quality checks",
        "t3_intro": (
            "Every pre-processing step below is justified by the dataset's actual "
            "properties. Note that all data-dependent steps used for modeling are fitted "
            "**on the training set only** inside a scikit-learn `Pipeline` to prevent "
            "data leakage."
        ),
        "t3_s1": "#### 1. Missing value detection",
        "t3_s1_msg": (
            "Missing value check complete: **{n} missing values** found "
            "across all 5,000 rows and 13 columns. No imputation is required."
        ),
        "t3_s2": "#### 2. Correlation analysis of numeric variables",
        "t3_s2_chart": "Correlation heatmap of numeric predictors",
        "t3_s2_interp": (
            "- `Avg_Daily_Usage_Hours` and `Mental_Health_Score` show a strong "
            "negative correlation (**-0.82**): heavier social media use is strongly "
            "associated with lower mental health scores.\n"
            "- `Daily_Unlocks` also correlates negatively with `Mental_Health_Score` "
            "(**-0.79**) and positively with `Avg_Daily_Usage_Hours` (**+0.78**).\n"
            "- `Sleep_Hours_Per_Night` and `Study_Hours` correlate positively with "
            "`Mental_Health_Score` (**+0.77** and **+0.75**).\n"
            "- Because tree ensembles handle correlated features well without "
            "multicollinearity instability, we retain all predictors and evaluate their "
            "individual importance in Tab 4."
        ),
        "t3_s3": "#### 3. Anomaly handling: negative `Physical_Activity_Hours`",
        "t3_s3_desc": (
            "Inspecting `describe()` reveals **{n} rows** where "
            "`Physical_Activity_Hours` is negative (minimum `-0.4` hours), which is "
            "physically impossible. Inside our Pipeline (`FunctionTransformer`), we clip "
            "values below `0.0` to `0.0`. Because `0.0` is a fixed domain bound rather "
            "than a statistic learned from data, this step introduces zero data leakage."
        ),
        "t3_s3_cols": ["Metric", "Before clipping", "After clipping"],
        "t3_s3_metrics": ["Minimum", "Count < 0", "Mean", "Std Dev"],
        "t3_s4": "#### 4. Encoding of categorical variables (`OneHotEncoder`)",
        "t3_s4_desc": (
            "The dataset contains 5 categorical predictors (`Gender`, `Country`, "
            "`Academic_Level`, `Most_Used_Platform`, `Purpose_Of_Use`). Scikit-learn's "
            "`RandomForestClassifier` requires numeric inputs, so we apply "
            "`OneHotEncoder(handle_unknown='ignore')` inside a `ColumnTransformer` "
            "fitted **only on the training set**."
        ),
        "t3_s4_m1": "Raw predictor columns (before encoding)",
        "t3_s4_m2": "Model input columns (after OneHotEncoder on train set)",
        "t3_s5": "#### 5. Scale check and normalization decision",
        "t3_s5_title": "##### :material/balance: Scale check decision",
        "t3_s5_body": (
            "The numeric features operate on very different scales — for example, "
            "`Daily_Unlocks` ranges from `62` to `273`, whereas `Physical_Activity_Hours` "
            "ranges from `0.0` to `4.1` and `Avg_Daily_Usage_Hours` from `1.0` to `8.8`.\n\n"
            "If we used a distance-based algorithm like **k-Nearest Neighbors (kNN)**, "
            "normalization (`StandardScaler`) would be mandatory so `Daily_Unlocks` does not "
            "dominate Euclidean distances. However, because we use **Random Forest** in Tab 5 "
            "— a tree-based model that splits each feature independently by threshold — "
            "normalization is **not needed** and would not change tree splits."
        ),
        # Tab 4
        "t4_header": "Feature importance on the training set",
        "t4_intro": (
            "To avoid data leakage, feature importance is computed **only on the 80% "
            "training set** using the fitted `RandomForestClassifier` (`random_state=42`). "
            "For one-hot encoded categorical variables, we sum the Gini importances of "
            "all dummy columns belonging to each original feature."
        ),
        "t4_chart": "Random Forest feature importance (training set)",
        "t4_xlabel": "Relative importance (%)",
        "t4_ylabel": "Predictor",
        "t4_interp_title": "##### :material/insights: Interpretation of feature ranking",
        "t4_interp_body": (
            "- **Most important predictors:** {top_3} contribute the largest share of "
            "predictive power. This aligns directly with our Tab 2 visualizations, where "
            "heavy daily screen time, frequent phone unlocks, low sleep, and lower "
            "mental health scores clearly separated `High` and `Very High` stress "
            "students from `Low` stress students.\n"
            "- **Least important predictors:** {bottom_2} contribute very little, "
            "indicating that stress is driven far more by *how much* and *how compulsively* "
            "students use social media and rest than by demographic labels."
        ),
        # Tab 5
        "t5_header": "Model selection and leakage-free Pipeline",
        "t5_why": (
            "**Why Random Forest (`RandomForestClassifier`)?**\n"
            "1. **Mixed data types:** Our dataset combines 7 numeric features and "
            "5 categorical features (including high-cardinality `Country`).\n"
            "2. **Non-linear interactions:** Stress arises from interactions between "
            "screen time, sleep deprivation, and study load, which decision trees "
            "capture naturally.\n"
            "3. **Scale invariance:** As noted in Tab 3, Random Forest does not "
            "require feature scaling.\n\n"
            "**Pipeline structure (fitted on 80% training set only):**\n"
            "1. `FunctionTransformer(clip_negative_activity)` — clips negative "
            "`Physical_Activity_Hours` to `0.0`.\n"
            "2. `ColumnTransformer` — passes numeric features through and applies "
            "`OneHotEncoder(handle_unknown='ignore')` to categorical features.\n"
            "3. `RandomForestClassifier(n_estimators=150, random_state=42)`."
        ),
        "t5_perf_title": "#### Test set performance",
        "t5_acc": "Accuracy",
        "t5_err": "Error rate",
        "t5_perf_cap": "Evaluated on {n} unseen test samples (20% stratified split).",
        "t5_cm_title": "#### Confusion matrix (test set)",
        "t5_cm_chart": "Confusion matrix on test set",
        "t5_cm_xlabel": "Predicted label",
        "t5_cm_ylabel": "True label",
        "t5_rep_title": "#### Per-class classification report",
        # Tab 6
        "t6_header": "Predict student stress level",
        "t6_intro": (
            "Enter a student's daily digital habits and lifestyle values below. "
            "Your input is passed through the exact same fitted scikit-learn `Pipeline` "
            "used in Tab 5."
        ),
        "t6_rel_title": "#### Model reliability",
        "t6_rel_cap": (
            "Predictions are produced by the Random Forest Pipeline trained on "
            "4,000 student records and verified on 1,000 unseen test records."
        ),
        "f_age": "Age",
        "f_gender": "Gender",
        "f_academic": "Academic level",
        "f_country": "Country",
        "f_platform": "Most used platform",
        "f_purpose": "Purpose of use",
        "f_usage": "Daily usage (hrs)",
        "f_unlocks": "Daily phone unlocks",
        "f_study": "Study (hrs/day)",
        "f_activity": "Physical activity (hrs)",
        "f_sleep": "Sleep (hrs/night)",
        "f_mental": "Mental health (1–10)",
        "f_submit": "Predict stress level",
        "t6_res_title": "#### Prediction result",
        "t6_res_label": "Predicted stress level",
        "t6_res_conf": "Confidence: {prob:.1f}%",
        "t6_prob_xlabel": "Probability (%)",
        "t6_prob_col": "Stress level",
    },
    "TR": {
        "title_suffix": "Öğrenci Stres Sınıflandırıcısı",
        "subtitle": (
            "Günlük sosyal medya alışkanlıklarının, uyku ve yaşam tarzı faktörlerinin "
            "öğrenci stres düzeyleriyle ilişkisini inceleyen etkileşimli veri bilimi akışı."
        ),
        "sidebar_header": "Model özeti",
        "sidebar_badge": "Veri sızıntısız",
        "sidebar_algo_label": "**Algoritma:** Random Forest Sınıflandırıcı",
        "sidebar_split_label": "**Bölümleme:** %80 eğitim / %20 test (`random_state=42`)",
        "sidebar_acc": "Test doğruluğu",
        "sidebar_err": "Test hata oranı",
        "sidebar_caption": (
            "Veri sızıntısını önlemek için tüm ön işleme adımları yalnızca eğitim "
            "seti üzerinde scikit-learn Pipeline içinde eğitilir."
        ),
        "tabs": [
            ":material/dataset: Veri genel bakışı",
            ":material/bar_chart: Veri görselleştirme",
            ":material/tune: Veri ön işleme",
            ":material/star: Özellik önemi",
            ":material/model_training: Sınıflandırma modeli",
            ":material/online_prediction: Tahmin yap",
        ],
        # Tab 1
        "t1_problem_header": "Problem tanımı ve güncellik",
        "t1_problem_body": (
            "Aşırı sosyal medya kullanımı, sık telefon kontrolü ve uyku düzensizliği "
            "öğrencilerin dijital iyi oluşu için temel sorunlar haline gelmiştir. Günlük "
            "ekran alışkanlıkları ve yaşam tarzı rutinlerinden bir öğrencinin **stres "
            "düzeyini** (`Low`, `Medium`, `High`, `Very High`) tahmin etmek; üniversite "
            "danışmanlık merkezlerinin, eğitimcilerin ve dijital iyi oluş araçlarının "
            "yüksek riskli örüntüleri erken fark etmesine yardımcı olur."
        ),
        "t1_dataset_card": (
            "**Veri Seti:** Student Social Media and Mental Health Impact  \n"
            "**Kaynak:** [GitHub — End-to-End ML Pipeline for Behavioral Health]"
            "({url})  \n"
            "**Gözlem birimi:** Her satır **bir öğrenciyi**; demografik bilgilerini, "
            "günlük sosyal medya kullanımını, yaşam tarzı alışkanlıklarını ve beyan ettiği "
            "stres düzeyini temsil eder."
        ),
        "kpi_rows": "Toplam satır",
        "kpi_rows_delta": "Öğrenci kaydı",
        "kpi_cols": "Toplam sütun",
        "kpi_cols_delta": "12 değişken · 1 hedef",
        "kpi_feats": "Tahmin değişkeni",
        "kpi_feats_delta": "7 sayısal · 5 kategorik",
        "kpi_classes": "Hedef sınıfı",
        "kpi_classes_delta": "Low – Very High",
        "t1_preview": "Veri seti önizlemesi",
        "t1_schema": "Sütun tipleri ve eksik değerler",
        "t1_dist": "Hedef sınıf dağılımı (Stress_Level)",
        "t1_dist_chart_title": "Stres düzeyi sınıflarının dağılımı",
        "t1_dist_xlabel": "Stres düzeyi",
        "t1_dist_ylabel": "Öğrenci sayısı",
        "t1_stats": "Özet istatistikler (sayısal değişkenler)",
        "role_target": "Hedef",
        "role_predictor": "Tahminleyici",
        "schema_cols": ["Sütun", "Rol", "Veri tipi", "Benzersiz değer", "Eksik"],
        # Tab 2
        "t2_header": "Keşifçi görselleştirmeler",
        "t2_intro": (
            "Günlük dijital alışkanlıkların ve yaşam tarzı metriklerinin dört `Stress_Level` "
            "sınıfına göre nasıl farklılaştığını incelemek için aşağıdan değişken seçin."
        ),
        "t2_interp_title": "##### :material/insights: Yorum",
        "t2_c1_title": "#### 1. Saçılım grafiği: stres düzeyine göre iki sayısal değişken",
        "t2_c1_x": "X ekseni değişkeni",
        "t2_c1_y": "Y ekseni değişkeni",
        "t2_c1_sample": "1.200 satırlık örneklem",
        "t2_c1_interp": (
            "**Grafik ne gösteriyor:** Her nokta stres düzeyine göre renklendirilmiş bir "
            "öğrenciyi temsil eder.\n\n"
            "**Gözlem:** Günlük sosyal medya kullanımı yüksek ve uyku süresi düşük olan "
            "öğrenciler `High` ve `Very High` stres sınıflarında yoğunlaşırken, `Low` stresli "
            "öğrenciler düşük kullanım ve yüksek uyku bölgesinde toplanmaktadır.\n\n"
            "**Sınıflandırma açısından anlamı:** Sınıflar ortada kısmi örtüşmeyle birlikte "
            "çapraz bantlar oluşturduğu için doğrusal olmayan karar sınırları (Random Forest "
            "gibi) bu ayrımı başarıyla yakalayabilir."
        ),
        "t2_c2_title": "#### 2. Kutu grafiği: sayısal bir değişkenin stres sınıflarına göre karşılaştırması",
        "t2_c2_var": "Karşılaştırılacak değişken",
        "t2_c2_chart": "Stres sınıflarına göre {var}",
        "t2_c2_interp": (
            "**Grafik ne gösteriyor:** Seçilen değişkenin her stres grubu için medyanını, "
            "çeyrekler arası açıklığını (IQR) ve aykırı değerlerini gösterir.\n\n"
            "**Gözlem:** `Daily_Unlocks` için medyan değer `Low` (~115 kilit açma/gün) "
            "grubundan `Very High` (~210 kilit açma/gün) grubuna doğru belirgin biçimde "
            "artmakta ve çeyrekler arası aralıklar net şekilde ayrışmaktadır.\n\n"
            "**Sınıflandırma açısından anlamı:** Sınıflar arasındaki güçlü tekdüze artış "
            "bu değişkeni stres sınıflandırması için yüksek sinyalli bir tahminleyici yapar."
        ),
        "t2_c3_title": "#### 3. Histogram: sayısal bir değişkenin dağılımı",
        "t2_c3_var": "Histogram değişkeni",
        "t2_c3_chart": "Stres düzeyine göre {var} dağılımı",
        "t2_c3_ylabel": "Sayı",
        "t2_c3_interp": (
            "**Grafik ne gösteriyor:** Seçilen sayısal özelliğin stres sınıfına göre frekans "
            "dağılımını ve yumuşatılmış yoğunluk eğrisini gösterir.\n\n"
            "**Gözlem:** `Mental_Health_Score` genel olarak 6.2 civarında çan eğrisi "
            "sergilerken, `Very High` stresli öğrencilerde sola, `Low` stresli öğrencilerde "
            "sağa doğru keskin biçimde kaymaktadır.\n\n"
            "**Sınıflandırma açısından anlamı:** Belirgin sınıf tepeleri ruh sağlığı ve "
            "kullanım yoğunluğunun tamamlayıcı tahmin gücü taşıdığını doğrular."
        ),
        # Tab 3
        "t3_header": "Ön işleme adımları ve veri kalitesi kontrolleri",
        "t3_intro": (
            "Aşağıdaki her ön işleme adımı veri setinin gerçek özelliklerine dayanmaktadır. "
            "Modellemede kullanılan tüm veriye bağlı adımlar, veri sızıntısını önlemek için "
            "scikit-learn `Pipeline` içinde **yalnızca eğitim setine** uygulanır."
        ),
        "t3_s1": "#### 1. Eksik değer tespiti",
        "t3_s1_msg": (
            "Eksik değer kontrolü tamamlandı: 5.000 satır ve 13 sütunun tamamında "
            "**{n} eksik değer** bulundu. Doldurma (imputation) gerekmemektedir."
        ),
        "t3_s2": "#### 2. Sayısal değişkenlerin korelasyon analizi",
        "t3_s2_chart": "Sayısal tahminleyicilerin korelasyon ısı haritası",
        "t3_s2_interp": (
            "- `Avg_Daily_Usage_Hours` ile `Mental_Health_Score` arasında güçlü negatif "
            "korelasyon (**-0.82**) vardır: yoğun sosyal medya kullanımı düşük ruh sağlığı "
            "puanıyla yakından ilişkilidir.\n"
            "- `Daily_Unlocks`, `Mental_Health_Score` ile negatif (**-0.79**), "
            "`Avg_Daily_Usage_Hours` ile pozitif (**+0.78**) korelasyon gösterir.\n"
            "- `Sleep_Hours_Per_Night` ve `Study_Hours`, `Mental_Health_Score` ile "
            "pozitif korelasyonludur (**+0.77** ve **+0.75**).\n"
            "- Ağaç toplulukları çoklu doğrusal bağlantıdan etkilenmediği için tüm "
            "değişkenler korunmuş ve önem düzeyleri Sekme 4'te incelenmiştir."
        ),
        "t3_s3": "#### 3. Aykırı/hatalı değer düzeltme: negatif `Physical_Activity_Hours`",
        "t3_s3_desc": (
            "`describe()` incelendiğinde `Physical_Activity_Hours` değerinin fiziksel "
            "olarak imkânsız şekilde negatif olduğu **{n} satır** (en düşük `-0.4` saat) "
            "görülmektedir. Pipeline içindeki `FunctionTransformer` ile `0.0` altındaki "
            "değerler `0.0`'a kırpılır. `0.0` veriden öğrenilen bir istatistik değil sabit "
            "bir alan sınırı olduğu için sıfır veri sızıntısı oluşturur."
        ),
        "t3_s3_cols": ["Metrik", "Kırpma öncesi", "Kırpma sonrası"],
        "t3_s3_metrics": ["Minimum", "Sayı < 0", "Ortalama", "Std Sapma"],
        "t3_s4": "#### 4. Kategorik değişkenlerin kodlanması (`OneHotEncoder`)",
        "t3_s4_desc": (
            "Veri seti 5 kategorik değişken içerir (`Gender`, `Country`, `Academic_Level`, "
            "`Most_Used_Platform`, `Purpose_Of_Use`). `RandomForestClassifier` sayısal "
            "girdi gerektirdiğinden, yalnızca eğitim seti üzerinde eğitilen `ColumnTransformer` "
            "içinde `OneHotEncoder(handle_unknown='ignore')` uygulanır."
        ),
        "t3_s4_m1": "Ham değişken sütunu (kodlama öncesi)",
        "t3_s4_m2": "Model girdi sütunu (eğitim setinde OneHotEncoder sonrası)",
        "t3_s5": "#### 5. Ölçek kontrolü ve normalizasyon kararı",
        "t3_s5_title": "##### :material/balance: Ölçek kontrolü kararı",
        "t3_s5_body": (
            "Sayısal özellikler çok farklı ölçeklerdedir — örneğin `Daily_Unlocks` `62` ile "
            "`273` arasında değişirken, `Physical_Activity_Hours` `0.0`–`4.1` ve "
            "`Avg_Daily_Usage_Hours` `1.0`–`8.8` aralığındadır.\n\n"
            "**k-En Yakın Komşu (kNN)** gibi mesafe temelli bir algoritma kullansaydık, "
            "`Daily_Unlocks` değişkeninin Öklid mesafelerini domine etmemesi için "
            "normalizasyon (`StandardScaler`) zorunlu olurdu. Ancak Sekme 5'te her özelliği "
            "eşik değerle bağımsız bölen ağaç temelli **Random Forest** kullandığımız için "
            "normalizasyon **gerekli değildir**."
        ),
        # Tab 4
        "t4_header": "Eğitim seti üzerinde özellik önemi",
        "t4_intro": (
            "Veri sızıntısını önlemek için özellik önemi yalnızca **%80 eğitim seti** "
            "üzerinde eğitilen `RandomForestClassifier` (`random_state=42`) ile hesaplanır. "
            "One-hot kodlanmış kategorik değişkenler için alt sütunların Gini önemleri "
            "orijinal özellik altında toplanmıştır."
        ),
        "t4_chart": "Random Forest özellik önemi (eğitim seti)",
        "t4_xlabel": "Göreli önem (%)",
        "t4_ylabel": "Tahmin değişkeni",
        "t4_interp_title": "##### :material/insights: Özellik sıralaması yorumu",
        "t4_interp_body": (
            "- **En önemli değişkenler:** {top_3} tahmin gücünün en büyük payını "
            "oluşturmaktadır. Bu sonuç Sekme 2'deki grafiklerle doğrudan örtüşür: yüksek "
            "ekran süresi, sık telefon açma, az uyku ve düşük ruh sağlığı puanı `High` ve "
            "`Very High` stresli öğrencileri `Low` grubundan net şekilde ayırır.\n"
            "- **En az etkili değişkenler:** {bottom_2} çok düşük katkı sağlar; bu da "
            "stresin demografik etiketlerden çok öğrencilerin sosyal medyayı *ne kadar* "
            "ve *ne sıklıkla* kullandığıyla belirlendiğini gösterir."
        ),
        # Tab 5
        "t5_header": "Model seçimi ve veri sızıntısız Pipeline",
        "t5_why": (
            "**Neden Random Forest (`RandomForestClassifier`)?**\n"
            "1. **Karma veri tipleri:** Veri setimiz 7 sayısal ve 5 kategorik özelliği "
            "(yüksek kardinaliteli `Country` dahil) bir arada barındırır.\n"
            "2. **Doğrusal olmayan etkileşimler:** Stres; ekran süresi, uyku eksikliği ve "
            "ders yükü arasındaki etkileşimlerden doğar ve karar ağaçları bunu doğal olarak "
            "yakalar.\n"
            "3. **Ölçekten bağımsızlık:** Sekme 3'te belirtildiği gibi Random Forest özellik "
            "ölçeklemesi gerektirmez.\n\n"
            "**Pipeline yapısı (yalnızca %80 eğitim setinde eğitilir):**\n"
            "1. `FunctionTransformer(clip_negative_activity)` — negatif "
            "`Physical_Activity_Hours` değerlerini `0.0`'a kırpar.\n"
            "2. `ColumnTransformer` — sayısal özellikleri geçirir, kategoriklere "
            "`OneHotEncoder(handle_unknown='ignore')` uygular.\n"
            "3. `RandomForestClassifier(n_estimators=150, random_state=42)`."
        ),
        "t5_perf_title": "#### Test seti performansı",
        "t5_acc": "Doğruluk",
        "t5_err": "Hata oranı",
        "t5_perf_cap": "Görülmemiş {n} test örneği (%20 katmanlı ayrım) üzerinde ölçüldü.",
        "t5_cm_title": "#### Karışıklık matrisi (test seti)",
        "t5_cm_chart": "Test seti karışıklık matrisi",
        "t5_cm_xlabel": "Tahmin edilen etiket",
        "t5_cm_ylabel": "Gerçek etiket",
        "t5_rep_title": "#### Sınıf bazlı sınıflandırma raporu",
        # Tab 6
        "t6_header": "Öğrenci stres düzeyini tahmin et",
        "t6_intro": (
            "Aşağıya bir öğrencinin günlük dijital alışkanlıklarını ve yaşam tarzı "
            "değerlerini girin. Girdiniz Sekme 5'te eğitilen aynı scikit-learn `Pipeline` "
            "üzerinden geçirilir."
        ),
        "t6_rel_title": "#### Model güvenilirliği",
        "t6_rel_cap": (
            "Tahminler 4.000 öğrenci kaydıyla eğitilen ve 1.000 görülmemiş test kaydında "
            "doğrulanan Random Forest Pipeline tarafından üretilir."
        ),
        "f_age": "Yaş",
        "f_gender": "Cinsiyet",
        "f_academic": "Eğitim düzeyi",
        "f_country": "Ülke",
        "f_platform": "En sık kullanılan platform",
        "f_purpose": "Kullanım amacı",
        "f_usage": "Günlük kullanım (saat)",
        "f_unlocks": "Günlük telefon açma",
        "f_study": "Ders çalışma (saat/gün)",
        "f_activity": "Fiziksel aktivite (saat)",
        "f_sleep": "Uyku süresi (saat/gece)",
        "f_mental": "Ruh sağlığı puanı (1–10)",
        "f_submit": "Stres düzeyini tahmin et",
        "t6_res_title": "#### Tahmin sonucu",
        "t6_res_label": "Tahmin edilen stres düzeyi",
        "t6_res_conf": "Güven oranı: %{prob:.1f}",
        "t6_prob_xlabel": "Olasılık (%)",
        "t6_prob_col": "Stres düzeyi",
    },
}
