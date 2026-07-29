"""
Hospital Patient ML Dashboard
Streamlit app for all 6 prediction tasks from the hospital dataset.
Run with:  streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score, f1_score, recall_score, precision_score,
    confusion_matrix, ConfusionMatrixDisplay,
    roc_auc_score, roc_curve, classification_report
)

# ─────────────────────────────────────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Hospital ML Dashboard",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─────────────────────────────────────────────────────────────────────────────
# CUSTOM CSS
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    /* Main background */
    .stApp { background-color: #0f1117; color: #e0e0e0; }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1a1f2e 0%, #151922 100%);
        border-right: 1px solid #2d3748;
    }

    /* Metric cards */
    [data-testid="stMetric"] {
        background: #1e2535;
        border: 1px solid #2d3748;
        border-radius: 10px;
        padding: 12px 16px;
    }
    [data-testid="stMetricValue"] { color: #63b3ed; font-size: 1.6rem !important; }
    [data-testid="stMetricLabel"] { color: #a0aec0; font-size: 0.75rem !important; }

    /* Section headers */
    .section-header {
        background: linear-gradient(90deg, #2b6cb0, #2d3748);
        border-radius: 8px;
        padding: 10px 18px;
        margin: 18px 0 10px 0;
        font-size: 1.05rem;
        font-weight: 700;
        color: #bee3f8;
        border-left: 4px solid #63b3ed;
    }

    /* Prediction result cards */
    .pred-card {
        border-radius: 10px;
        padding: 16px 20px;
        margin: 6px 0;
        font-size: 0.95rem;
        font-weight: 600;
        text-align: center;
    }
    .pred-yes  { background: linear-gradient(135deg,#742a2a,#9b2c2c); border: 1px solid #fc8181; color: #fed7d7; }
    .pred-no   { background: linear-gradient(135deg,#1a365d,#2a4365); border: 1px solid #63b3ed; color: #bee3f8; }
    .pred-med  { background: linear-gradient(135deg,#2d3748,#4a5568); border: 1px solid #68d391; color: #c6f6d5; }

    /* Info box */
    .info-box {
        background: #1e2535;
        border: 1px solid #2d3748;
        border-left: 4px solid #9f7aea;
        border-radius: 8px;
        padding: 12px 16px;
        margin: 10px 0;
        font-size: 0.88rem;
        color: #d6bcfa;
        line-height: 1.6;
    }

    /* Tab styling */
    .stTabs [data-baseweb="tab"] {
        background: #1e2535;
        color: #a0aec0;
        border-radius: 6px 6px 0 0;
        padding: 8px 18px;
        font-weight: 600;
    }
    .stTabs [aria-selected="true"] {
        background: #2b6cb0 !important;
        color: #fff !important;
    }

    /* Dividers */
    hr { border-color: #2d3748; }

    /* Selectbox / slider labels */
    label { color: #a0aec0 !important; }

    /* Buttons */
    .stButton > button {
        background: linear-gradient(90deg, #2b6cb0, #4299e1);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 10px 28px;
        font-weight: 700;
        width: 100%;
        font-size: 1rem;
        transition: all 0.2s;
    }
    .stButton > button:hover {
        background: linear-gradient(90deg, #3182ce, #63b3ed);
        transform: translateY(-1px);
        box-shadow: 0 4px 12px rgba(99,179,237,0.35);
    }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# DATA LOADING & PREPROCESSING  (cached so it only runs once)
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_data
def load_and_prepare():
    df = pd.read_csv('hospital data analysis.csv')

    # Feature engineering
    df['Age_Group']    = pd.cut(df['Age'], bins=[0,35,50,65,100],
                                 labels=['Young','Middle_Aged','Senior','Elderly'], right=True)
    df['Cost_per_Day'] = (df['Cost'] / df['Length_of_Stay']).round(2)
    df['Is_Senior']    = (df['Age'] > 60).astype(int)

    # New target columns
    df['Cost_Level'] = pd.cut(df['Cost'], bins=[0,3000,10000,25001],
                               labels=['Low','Medium','High'])
    df['LOS_Cat']    = pd.cut(df['Length_of_Stay'], bins=[0,20,40,77],
                               labels=['Short','Medium','Long'])
    cmap = {
        'Heart Disease':'Cardiac','Heart Attack':'Cardiac',
        'Stroke':'Cardiac','Hypertension':'Cardiac',
        'Cancer':'Oncology','Prostate Cancer':'Oncology',
        'Diabetes':'Metabolic','Kidney Stones':'Metabolic',
        'Fractured Arm':'Trauma','Fractured Leg':'Trauma',
        'Appendicitis':'Trauma','Osteoarthritis':'Trauma',
        'Allergic Reaction':'Acute','Respiratory Infection':'Acute','Childbirth':'Acute'
    }
    df['Condition_Cat'] = df['Condition'].map(cmap)
    return df


@st.cache_resource
def train_all_models(_df):
    """Train all models for all 6 tasks. Cached so training happens only once."""

    df_enc = _df.drop(columns=['Patient_ID']).copy()
    le = LabelEncoder()
    label_maps = {}
    for col in df_enc.select_dtypes(include=['object','category']).columns:
        df_enc[col] = df_enc[col].astype(str)
        df_enc[col] = le.fit_transform(df_enc[col])
        label_maps[col] = dict(zip(le.classes_, le.transform(le.classes_).tolist()))

    BASE = ['Age','Gender','Condition','Procedure','Cost',
            'Length_of_Stay','Satisfaction','Age_Group','Cost_per_Day','Is_Senior']

    TASKS = {
        'Predict Readmission':        ('Readmission',    BASE,                              True,  ['No','Yes']),
        'Predict Outcome':            ('Outcome',        BASE + ['Readmission'],             True,  ['Recovered','Stable']),
        'Predict Cost Level':         ('Cost_Level',     ['Age','Gender','Condition','Procedure','Length_of_Stay',
                                                          'Satisfaction','Age_Group','Is_Senior','Readmission','Outcome'],
                                       False, ['High','Low','Medium']),
        'Predict Satisfaction Score': ('Satisfaction',   ['Age','Gender','Condition','Procedure','Cost',
                                                          'Length_of_Stay','Age_Group','Cost_per_Day',
                                                          'Is_Senior','Readmission','Outcome'],
                                       False, ['2','3','4','5']),
        'Predict LOS Category':       ('LOS_Cat',        ['Age','Gender','Condition','Procedure','Cost',
                                                          'Satisfaction','Age_Group','Is_Senior','Readmission','Outcome'],
                                       False, ['Long','Medium','Short']),
        'Predict Condition Category': ('Condition_Cat',  ['Age','Gender','Cost','Length_of_Stay',
                                                          'Satisfaction','Age_Group','Cost_per_Day',
                                                          'Is_Senior','Readmission','Outcome'],
                                       False, ['Acute','Cardiac','Metabolic','Oncology','Trauma']),
    }

    trained = {}
    for task_name, (target, feats, is_binary, class_names) in TASKS.items():
        X = df_enc[feats]
        y = df_enc[target]
        scaler = StandardScaler()
        X_s = pd.DataFrame(scaler.fit_transform(X), columns=X.columns)
        X_tr, X_te, y_tr, y_te = train_test_split(
            X_s, y, test_size=0.2, random_state=42, stratify=y)

        models = {
            'Logistic Regression': LogisticRegression(class_weight='balanced', max_iter=1000, random_state=42),
            'Decision Tree':       DecisionTreeClassifier(max_depth=5, min_samples_leaf=10, class_weight='balanced', random_state=42),
            'KNN (k=7)':           KNeighborsClassifier(n_neighbors=7),
        }
        task_models = {}
        for mname, model in models.items():
            model.fit(X_tr, y_tr)
            y_pred  = model.predict(X_te)
            avg     = 'binary' if is_binary else 'weighted'
            metrics = {
                'Accuracy' : round(accuracy_score(y_te, y_pred)*100, 1),
                'Precision': round(precision_score(y_te, y_pred, average=avg, zero_division=0)*100, 1),
                'Recall'   : round(recall_score(y_te, y_pred, average=avg, zero_division=0)*100, 1),
                'F1-Score' : round(f1_score(y_te, y_pred, average=avg, zero_division=0)*100, 1),
            }
            if is_binary:
                y_proba = model.predict_proba(X_te)[:,1]
                metrics['AUC-ROC'] = round(roc_auc_score(y_te, y_proba), 3)
            task_models[mname] = {
                'model': model, 'scaler': scaler,
                'features': feats, 'metrics': metrics,
                'y_test': y_te, 'y_pred': y_pred,
                'is_binary': is_binary, 'class_names': class_names
            }
        trained[task_name] = task_models

    return trained, label_maps, df_enc


# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🏥 Hospital ML Dashboard")
    st.markdown("---")

    task_options = [
        'Predict Readmission',
        'Predict Outcome',
        'Predict Cost Level',
        'Predict Satisfaction Score',
        'Predict LOS Category',
        'Predict Condition Category',
    ]
    task_icons = ['🔁','💊','💰','⭐','🛏️','🩺']

    st.markdown("### 🎯 Select Prediction Task")
    selected_task = st.selectbox(
        "What do you want to predict?",
        task_options,
        format_func=lambda x: task_icons[task_options.index(x)] + "  " + x
    )

    st.markdown("---")
    st.markdown("### 👤 Patient Details")
    st.caption("Fill in the patient information below")

    conditions = [
        'Allergic Reaction','Appendicitis','Cancer','Childbirth',
        'Diabetes','Fractured Arm','Fractured Leg','Heart Attack',
        'Heart Disease','Hypertension','Kidney Stones','Osteoarthritis',
        'Prostate Cancer','Respiratory Infection','Stroke'
    ]
    procedures = [
        'Allergy Shots','Appendectomy','Bone Grafting','Chemotherapy',
        'C-Section','Dialysis','Hip Replacement','Insulin Therapy',
        'Lithotripsy','Angioplasty','Physical Therapy','Bypass Surgery',
        'Radiation Therapy','Antibiotic Treatment','Thrombolysis'
    ]

    p_age       = st.slider("Age", 18, 90, 55)
    p_gender    = st.selectbox("Gender", ["Female", "Male"])
    p_condition = st.selectbox("Medical Condition", conditions)
    p_procedure = st.selectbox("Procedure", procedures)
    p_cost      = st.slider("Treatment Cost ($)", 100, 25000, 8000, step=100)
    p_los       = st.slider("Length of Stay (days)", 1, 76, 30)
    p_sat       = st.select_slider("Satisfaction Rating", [2, 3, 4, 5], value=4)
    p_readm     = st.selectbox("Readmission", ["No", "Yes"])
    p_outcome   = st.selectbox("Outcome", ["Recovered", "Stable"])

    st.markdown("---")
    predict_btn = st.button("🔮  Run Prediction", use_container_width=True)


# ─────────────────────────────────────────────────────────────────────────────
# LOAD DATA & TRAIN
# ─────────────────────────────────────────────────────────────────────────────
df_raw = load_and_prepare()

with st.spinner("Training models on hospital data... (first load only)"):
    trained_tasks, label_maps, df_enc = train_all_models(df_raw)


# ─────────────────────────────────────────────────────────────────────────────
# HEADER
# ─────────────────────────────────────────────────────────────────────────────
col_h1, col_h2 = st.columns([3, 1])
with col_h1:
    st.markdown(f"# 🏥 Hospital Patient ML Dashboard")
    st.markdown(f"**Current Task:** `{selected_task}`  |  "
                f"**Dataset:** 984 patients  |  "
                f"**Models:** Logistic Regression · Decision Tree · KNN")
with col_h2:
    st.markdown("")
    total_tasks  = len(trained_tasks)
    total_models = 3
    st.metric("Prediction Tasks", total_tasks)

st.markdown("---")


# ─────────────────────────────────────────────────────────────────────────────
# TABS
# ─────────────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs([
    "🔮 Predict Patient",
    "📊 Model Performance",
    "📈 EDA Overview",
    "📖 How It Works"
])


# ══════════════════════════════════════════════════════════════════════════
# TAB 1 — PREDICT PATIENT
# ══════════════════════════════════════════════════════════════════════════
with tab1:
    st.markdown(f'<div class="section-header">🔮 Prediction for Selected Task: {selected_task}</div>',
                unsafe_allow_html=True)

    # Build patient input dict
    age_group  = ('Young' if p_age <= 35 else
                  'Middle_Aged' if p_age <= 50 else
                  'Senior' if p_age <= 65 else 'Elderly')
    cost_pd    = round(p_cost / p_los, 2)
    is_senior  = 1 if p_age > 60 else 0

    patient_raw = {
        'Age': p_age, 'Gender': p_gender, 'Condition': p_condition,
        'Procedure': p_procedure, 'Cost': p_cost, 'Length_of_Stay': p_los,
        'Satisfaction': p_sat, 'Age_Group': age_group,
        'Cost_per_Day': cost_pd, 'Is_Senior': is_senior,
        'Readmission': p_readm, 'Outcome': p_outcome
    }

    # Encode patient using stored label maps
    patient_enc = {}
    for k, v in patient_raw.items():
        if k in label_maps:
            mapping = label_maps[k]
            patient_enc[k] = mapping.get(str(v), 0)
        else:
            patient_enc[k] = v

    # Show patient summary
    st.markdown("#### Patient Summary")
    pc1, pc2, pc3, pc4, pc5 = st.columns(5)
    pc1.metric("Age", f"{p_age} yrs", f"({age_group})")
    pc2.metric("Gender", p_gender)
    pc3.metric("Condition", p_condition)
    pc4.metric("Cost", f"${p_cost:,}", f"${cost_pd}/day")
    pc5.metric("Stay", f"{p_los} days", f"{'Senior' if is_senior else 'Non-Senior'}")

    st.markdown("---")

    if predict_btn or True:   # show predictions always, update when button pressed
        task_models = trained_tasks[selected_task]
        _, (target, feats, is_binary, class_names) = list({
            'Predict Readmission':        ('Readmission',   None, True,  ['No','Yes']),
            'Predict Outcome':            ('Outcome',       None, True,  ['Recovered','Stable']),
            'Predict Cost Level':         ('Cost_Level',    None, False, ['High','Low','Medium']),
            'Predict Satisfaction Score': ('Satisfaction',  None, False, ['2','3','4','5']),
            'Predict LOS Category':       ('LOS_Cat',       None, False, ['Long','Medium','Short']),
            'Predict Condition Category': ('Condition_Cat', None, False, ['Acute','Cardiac','Metabolic','Oncology','Trauma']),
        }.items())[task_options.index(selected_task)]

        st.markdown("#### Predictions from All 3 Models")
        pcols = st.columns(3)

        all_preds = []
        all_probas = []

        for idx, (mname, mdata) in enumerate(task_models.items()):
            model   = mdata['model']
            scaler  = mdata['scaler']
            mfeats  = mdata['features']

            # Build feature vector for this model's features
            feat_vec = np.array([[patient_enc.get(f, 0) for f in mfeats]])
            feat_vec_s = scaler.transform(feat_vec)

            pred   = model.predict(feat_vec_s)[0]
            proba  = model.predict_proba(feat_vec_s)[0]
            all_preds.append(pred)
            all_probas.append(proba)

            # Decode prediction
            if target in label_maps:
                inv_map = {v: k for k, v in label_maps[target].items()}
                pred_label = inv_map.get(int(pred), str(pred))
            else:
                pred_label = str(pred)

            conf = max(proba) * 100

            with pcols[idx]:
                card_cls = "pred-yes" if pred_label in ['Yes','Stable','High','Long'] else \
                           "pred-no"  if pred_label in ['No','Recovered','Low','Short'] else \
                           "pred-med"
                st.markdown(
                    f'<div class="pred-card {card_cls}">'
                    f'<div style="font-size:0.75rem;margin-bottom:4px;opacity:0.8">{mname}</div>'
                    f'<div style="font-size:1.6rem;margin:4px 0">🎯 {pred_label}</div>'
                    f'<div style="font-size:0.85rem;opacity:0.9">Confidence: {conf:.1f}%</div>'
                    f'</div>',
                    unsafe_allow_html=True
                )

                # Probability bar chart
                fig, ax = plt.subplots(figsize=(3.5, 2.2))
                fig.patch.set_facecolor('#1e2535')
                ax.set_facecolor('#1e2535')
                classes_disp = mdata['class_names']
                bar_colors = ['#63b3ed' if c != str(pred_label) else '#fc8181'
                              for c in classes_disp]
                ax.barh(classes_disp, proba[:len(classes_disp)],
                        color=bar_colors, edgecolor='none', height=0.5)
                ax.set_xlim(0, 1)
                ax.set_title('Probability', color='#a0aec0', fontsize=9)
                for spine in ax.spines.values():
                    spine.set_visible(False)
                ax.tick_params(colors='#a0aec0', labelsize=8)
                ax.xaxis.label.set_color('#a0aec0')
                plt.tight_layout()
                st.pyplot(fig)
                plt.close()

        # Majority vote
        st.markdown("---")
        from collections import Counter
        vote_raw   = Counter(all_preds).most_common(1)[0][0]
        if target in label_maps:
            inv_map    = {v: k for k, v in label_maps[target].items()}
            vote_label = inv_map.get(int(vote_raw), str(vote_raw))
        else:
            vote_label = str(vote_raw)

        agree = len(set(all_preds)) == 1
        agreement_txt = "✅ All 3 models agree!" if agree else "⚠️ Models disagree — lower confidence"

        st.markdown(
            f'<div style="background:linear-gradient(135deg,#1a365d,#2c3e6b);border:2px solid #63b3ed;'
            f'border-radius:12px;padding:20px;text-align:center;margin:10px 0">'
            f'<div style="font-size:0.9rem;color:#a0aec0;margin-bottom:6px">Majority Vote Result</div>'
            f'<div style="font-size:2.2rem;font-weight:800;color:#63b3ed">{vote_label}</div>'
            f'<div style="font-size:0.9rem;color:#68d391;margin-top:6px">{agreement_txt}</div>'
            f'</div>',
            unsafe_allow_html=True
        )

        # Explain the prediction
        explanations = {
            'Predict Readmission': "**Readmission** means the patient returns to hospital after discharge. "
                                   "Higher cost, longer stay, and cardiac conditions increase this risk.",
            'Predict Outcome': "**Outcome** is the patient's health status at discharge. "
                               "'Recovered' = fully healed. 'Stable' = improved but not fully healed.",
            'Predict Cost Level': "**Cost Level** predicts whether the total treatment will be Low (< $3K), "
                                  "Medium ($3K–$10K), or High (> $10K). Condition type is the strongest driver.",
            'Predict Satisfaction Score': "**Satisfaction** is the patient's experience rating (2–5). "
                                          "Simpler, fully recovered cases tend to score higher.",
            'Predict LOS Category': "**Length of Stay** predicts if the patient stays Short (< 20 days), "
                                    "Medium (21–40 days), or Long (41+ days).",
            'Predict Condition Category': "**Condition Category** groups the patient into one of 5 medical "
                                          "domains: Cardiac, Oncology, Trauma, Metabolic, or Acute.",
        }
        st.markdown(
            f'<div class="info-box">💡 <b>What does this mean?</b><br>{explanations[selected_task]}</div>',
            unsafe_allow_html=True
        )


# ══════════════════════════════════════════════════════════════════════════
# TAB 2 — MODEL PERFORMANCE
# ══════════════════════════════════════════════════════════════════════════
with tab2:
    st.markdown('<div class="section-header">📊 Model Performance on Test Data</div>',
                unsafe_allow_html=True)

    # Summary table across all tasks
    summary_rows = []
    for tname, tmodels in trained_tasks.items():
        for mname, mdata in tmodels.items():
            row = {'Task': tname, 'Model': mname}
            row.update(mdata['metrics'])
            summary_rows.append(row)
    summary_df = pd.DataFrame(summary_rows)

    # Show metrics for selected task
    st.markdown(f"#### Selected Task: {selected_task}")
    task_df = summary_df[summary_df['Task'] == selected_task].drop(columns=['Task']).reset_index(drop=True)
    st.dataframe(task_df.set_index('Model'), use_container_width=True)

    # Bar chart
    fig, ax = plt.subplots(figsize=(10, 3.5))
    fig.patch.set_facecolor('#1e2535')
    ax.set_facecolor('#1e2535')
    metrics_plot = [c for c in ['Accuracy','Precision','Recall','F1-Score'] if c in task_df.columns]
    x = np.arange(len(metrics_plot))
    w = 0.25
    colors = ['#63b3ed','#fc8181','#68d391']
    for i, (_, row) in enumerate(task_df.iterrows()):
        vals = [row[m] for m in metrics_plot]
        bars = ax.bar(x + i*w, vals, w, label=row['Model'],
                      color=colors[i], edgecolor='none', alpha=0.9)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.5,
                    str(v), ha='center', fontsize=7.5, color='white', fontweight='bold')
    ax.set_xticks(x + w)
    ax.set_xticklabels(metrics_plot, color='#a0aec0')
    ax.set_ylabel('%', color='#a0aec0')
    ax.set_ylim(0, 115)
    ax.set_title(f'{selected_task} — Model Comparison', color='#e0e0e0')
    ax.legend(facecolor='#2d3748', edgecolor='none', labelcolor='#e0e0e0')
    for spine in ax.spines.values(): spine.set_color('#2d3748')
    ax.tick_params(colors='#a0aec0')
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

    st.markdown("---")
    st.markdown("#### All Tasks — F1-Score Heatmap")

    pivot = summary_df.pivot(index='Model', columns='Task', values='F1-Score')
    fig2, ax2 = plt.subplots(figsize=(14, 3))
    fig2.patch.set_facecolor('#1e2535')
    ax2.set_facecolor('#1e2535')
    sns.heatmap(pivot, annot=True, fmt='.1f', cmap='Blues',
                linewidths=0.5, linecolor='#2d3748',
                ax=ax2, cbar_kws={'shrink': 0.8},
                annot_kws={'color': 'white', 'fontsize': 10})
    ax2.set_title('F1-Score (%) — All Models × All Tasks', color='#e0e0e0', pad=10)
    ax2.tick_params(colors='#a0aec0', labelsize=8)
    ax2.set_xlabel('', color='#a0aec0')
    ax2.set_ylabel('', color='#a0aec0')
    plt.xticks(rotation=20, ha='right')
    plt.tight_layout()
    st.pyplot(fig2)
    plt.close()

    # Confusion matrix for selected task + best model
    st.markdown("---")
    st.markdown(f"#### Confusion Matrix — {selected_task}")
    best_model_name = task_df.loc[task_df['F1-Score'].idxmax(), 'Model']
    st.caption(f"Showing best model: **{best_model_name}**")

    bm_data = trained_tasks[selected_task][best_model_name]
    cm = confusion_matrix(bm_data['y_test'], bm_data['y_pred'])
    fig3, ax3 = plt.subplots(figsize=(5, 4))
    fig3.patch.set_facecolor('#1e2535')
    ax3.set_facecolor('#1e2535')
    disp = ConfusionMatrixDisplay(confusion_matrix=cm,
                                   display_labels=bm_data['class_names'])
    disp.plot(ax=ax3, colorbar=False, cmap='Blues')
    ax3.set_title(f'{best_model_name}\nConfusion Matrix', color='#e0e0e0')
    ax3.tick_params(colors='#a0aec0', labelsize=8)
    plt.setp(ax3.get_xticklabels(), rotation=30, ha='right', color='#a0aec0')
    plt.setp(ax3.get_yticklabels(), color='#a0aec0')
    ax3.xaxis.label.set_color('#a0aec0')
    ax3.yaxis.label.set_color('#a0aec0')
    plt.tight_layout()
    col_cm, _ = st.columns([1, 1])
    with col_cm:
        st.pyplot(fig3)
    plt.close()


# ══════════════════════════════════════════════════════════════════════════
# TAB 3 — EDA OVERVIEW
# ══════════════════════════════════════════════════════════════════════════
with tab3:
    st.markdown('<div class="section-header">📈 Dataset Overview (EDA)</div>',
                unsafe_allow_html=True)

    # KPI row
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Total Patients",   "984")
    k2.metric("Recovery Rate",    "60.1%", "+vs baseline")
    k3.metric("Readmission Rate", "26.8%", "-target")
    k4.metric("Avg Cost",         "$8,367")
    k5.metric("Avg Satisfaction", "3.60/5")

    st.markdown("---")
    ec1, ec2 = st.columns(2)

    with ec1:
        # Readmission by condition category
        df_plot = df_raw.copy()
        cmap2 = {
            'Heart Disease':'Cardiac','Heart Attack':'Cardiac','Stroke':'Cardiac','Hypertension':'Cardiac',
            'Cancer':'Oncology','Prostate Cancer':'Oncology','Diabetes':'Metabolic','Kidney Stones':'Metabolic',
            'Fractured Arm':'Trauma','Fractured Leg':'Trauma','Appendicitis':'Trauma','Osteoarthritis':'Trauma',
            'Allergic Reaction':'Acute','Respiratory Infection':'Acute','Childbirth':'Acute'
        }
        df_plot['Category'] = df_plot['Condition'].map(cmap2)
        readm_pct = df_plot.groupby('Category')['Readmission'].apply(
            lambda x: (x=='Yes').mean()*100).sort_values()

        fig_e1, ax_e1 = plt.subplots(figsize=(6, 3.5))
        fig_e1.patch.set_facecolor('#1e2535')
        ax_e1.set_facecolor('#1e2535')
        colors_e = ['#68d391','#f6e05e','#f6ad55','#fc8181','#e53e3e']
        bars_e = ax_e1.barh(readm_pct.index, readm_pct.values,
                             color=colors_e, edgecolor='none', height=0.55)
        for bar in bars_e:
            ax_e1.text(bar.get_width()+0.5, bar.get_y()+bar.get_height()/2,
                       f'{bar.get_width():.1f}%', va='center', color='white', fontsize=9)
        ax_e1.set_title('Readmission Rate by Category', color='#e0e0e0')
        ax_e1.set_xlabel('Readmission Rate (%)', color='#a0aec0')
        for spine in ax_e1.spines.values(): spine.set_color('#2d3748')
        ax_e1.tick_params(colors='#a0aec0')
        plt.tight_layout()
        st.pyplot(fig_e1)
        plt.close()

    with ec2:
        # Average cost by category
        avg_cost = df_plot.groupby('Category')['Cost'].mean().sort_values()
        fig_e2, ax_e2 = plt.subplots(figsize=(6, 3.5))
        fig_e2.patch.set_facecolor('#1e2535')
        ax_e2.set_facecolor('#1e2535')
        bars_e2 = ax_e2.barh(avg_cost.index, avg_cost.values,
                              color=['#63b3ed']*len(avg_cost), edgecolor='none', height=0.55)
        for bar in bars_e2:
            ax_e2.text(bar.get_width()+100, bar.get_y()+bar.get_height()/2,
                       f'${bar.get_width():,.0f}', va='center', color='white', fontsize=9)
        ax_e2.set_title('Average Treatment Cost by Category', color='#e0e0e0')
        ax_e2.set_xlabel('Average Cost ($)', color='#a0aec0')
        for spine in ax_e2.spines.values(): spine.set_color('#2d3748')
        ax_e2.tick_params(colors='#a0aec0')
        plt.tight_layout()
        st.pyplot(fig_e2)
        plt.close()

    ec3, ec4 = st.columns(2)

    with ec3:
        # Satisfaction distribution
        sat_counts = df_raw['Satisfaction'].value_counts().sort_index()
        fig_e3, ax_e3 = plt.subplots(figsize=(6, 3.5))
        fig_e3.patch.set_facecolor('#1e2535')
        ax_e3.set_facecolor('#1e2535')
        bar_cols = ['#fc8181','#f6ad55','#68d391','#63b3ed']
        ax_e3.bar(sat_counts.index.astype(str), sat_counts.values,
                  color=bar_cols, edgecolor='none', width=0.6)
        for i, v in zip(sat_counts.index, sat_counts.values):
            ax_e3.text(i-2, v+3, str(v), ha='center', color='white', fontsize=10, fontweight='bold')
        ax_e3.set_title('Satisfaction Score Distribution', color='#e0e0e0')
        ax_e3.set_xlabel('Score (1=Very Bad, 5=Excellent)', color='#a0aec0')
        ax_e3.set_ylabel('Number of Patients', color='#a0aec0')
        for spine in ax_e3.spines.values(): spine.set_color('#2d3748')
        ax_e3.tick_params(colors='#a0aec0')
        plt.tight_layout()
        st.pyplot(fig_e3)
        plt.close()

    with ec4:
        # Age group cost and readmission
        bins   = [0,35,50,65,100]
        labels = ['Young\n(≤35)','Middle\n(36-50)','Senior\n(51-65)','Elderly\n(65+)']
        df_plot['AgeGrp'] = pd.cut(df_plot['Age'], bins=bins, labels=labels, right=True)
        age_cost  = df_plot.groupby('AgeGrp', observed=False)['Cost'].mean()
        age_readm = df_plot.groupby('AgeGrp', observed=False)['Readmission'].apply(
            lambda x: (x=='Yes').mean()*100)

        fig_e4, ax_e4 = plt.subplots(figsize=(6, 3.5))
        fig_e4.patch.set_facecolor('#1e2535')
        ax_e4.set_facecolor('#1e2535')
        ax_r = ax_e4.twinx()
        x4 = np.arange(len(labels))
        ax_e4.bar(x4-0.2, age_cost.values, 0.35,
                  color='#63b3ed', edgecolor='none', alpha=0.85, label='Avg Cost ($)')
        ax_r.plot(x4+0.1, age_readm.values, 'o-',
                  color='#fc8181', linewidth=2, markersize=7, label='Readmission %')
        ax_e4.set_xticks(x4)
        ax_e4.set_xticklabels(labels, color='#a0aec0', fontsize=8)
        ax_e4.set_ylabel('Average Cost ($)', color='#63b3ed')
        ax_r.set_ylabel('Readmission Rate (%)', color='#fc8181')
        ax_e4.set_title('Cost & Readmission by Age Group', color='#e0e0e0')
        for spine in ax_e4.spines.values(): spine.set_color('#2d3748')
        for spine in ax_r.spines.values(): spine.set_color('#2d3748')
        ax_e4.tick_params(colors='#63b3ed')
        ax_r.tick_params(colors='#fc8181')
        lines1, labels1 = ax_e4.get_legend_handles_labels()
        lines2, labels2 = ax_r.get_legend_handles_labels()
        ax_e4.legend(lines1+lines2, labels1+labels2, facecolor='#2d3748',
                     edgecolor='none', labelcolor='#e0e0e0', fontsize=8)
        plt.tight_layout()
        st.pyplot(fig_e4)
        plt.close()


# ══════════════════════════════════════════════════════════════════════════
# TAB 4 — HOW IT WORKS
# ══════════════════════════════════════════════════════════════════════════
with tab4:
    st.markdown('<div class="section-header">📖 How This App Works</div>',
                unsafe_allow_html=True)

    st.markdown("""
### The ML Pipeline (What Happens Behind the Scenes)

```
📂 hospital data analysis.csv
           │
           ▼
🔧 Feature Engineering
   • Age_Group  (Young / Middle_Aged / Senior / Elderly)
   • Cost_per_Day  (Cost ÷ Length_of_Stay)
   • Is_Senior  (1 if Age > 60)
           │
           ▼
⚙️ Preprocessing
   • Label Encode all text columns → numbers
   • StandardScaler → scale to mean=0, std=1
   • 80/20 Stratified Train/Test Split
           │
           ▼
🤖 3 Models Trained per Task
   1. Logistic Regression  — straight-line boundary
   2. Decision Tree        — chain of Yes/No questions
   3. KNN (k=7)            — majority vote from 7 nearest patients
           │
           ▼
📊 Evaluation
   Accuracy · Precision · Recall · F1-Score · AUC-ROC
   Confusion Matrix · Feature Importance
```
""")

    st.markdown("---")
    st.markdown("### 6 Prediction Tasks")

    tasks_info = [
        ("🔁 Readmission",          "Binary (2 classes)",  "73% No / 27% Yes",     "Recall",    "Class imbalance"),
        ("💊 Outcome",              "Binary (2 classes)",  "60% Recovered / 40%",  "AUC-ROC",   "Well balanced"),
        ("💰 Cost Level",           "3-class",             "Low/Medium/High",       "F1-Score",  "Remove Cost (leakage)"),
        ("⭐ Satisfaction Score",   "4-class",             "2 / 3 / 4 / 5",        "F1-Score",  "Subjective target"),
        ("🛏️ LOS Category",        "3-class",             "Short/Medium/Long",     "F1-Score",  "Remove LOS (leakage)"),
        ("🩺 Condition Category",   "5-class",             "5 medical groups",      "Per-class", "Remove Condition (leakage)"),
    ]

    task_df_info = pd.DataFrame(tasks_info,
        columns=['Task','Type','Classes','Key Metric','Main Challenge'])
    st.dataframe(task_df_info.set_index('Task'), use_container_width=True)

    st.markdown("---")
    st.markdown("### Metric Guide")

    col_mg1, col_mg2 = st.columns(2)
    with col_mg1:
        st.markdown("""
| Metric | Meaning |
|--------|---------|
| **Accuracy** | % of all predictions that were correct |
| **Precision** | Of predicted positives, how many were right? |
| **Recall** | Of actual positives, how many did we catch? |
| **F1-Score** | Balance of Precision and Recall |
| **AUC-ROC** | Overall ranking ability (0.5=random, 1.0=perfect) |
""")
    with col_mg2:
        st.markdown("""
| AUC Range | Quality |
|-----------|---------|
| 0.50 – 0.60 | Poor (barely above random) |
| 0.60 – 0.70 | Fair |
| 0.70 – 0.80 | Good |
| 0.80 – 0.90 | Very Good |
| 0.90 – 1.00 | Excellent |
""")

    st.markdown("---")
    st.markdown(
        '<div class="info-box">💡 <b>Tip:</b> Use the sidebar to change the patient details and task, '
        'then switch to the <b>Predict Patient</b> tab to see how all 3 models respond to your input. '
        'The <b>Model Performance</b> tab shows how well each model did on data it never saw during training.</div>',
        unsafe_allow_html=True
    )
