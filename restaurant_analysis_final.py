import pandas as pd
import numpy as np
import scipy.stats as stats
import os
os.environ.setdefault('MPLCONFIGDIR', os.path.join(os.path.dirname(os.path.abspath(__file__)), '.matplotlib'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    classification_report,
    confusion_matrix,
    f1_score,
    mean_squared_error,
    r2_score
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# ==========================================
# 1. 문제 확인
# ==========================================
print("=== 1. 문제 확인 ===")
print("레스토랑 고객의 재방문율 저하 문제를 RFM 분석과 등급제 마케팅으로 해결하고자 함.")
print("핵심 질문: 고객 구매 패턴(RFM)이 재방문에 영향을 미치는가?")
print("           등급별 차별화 혜택이 재방문율을 높일 수 있는가?\n")

# ==========================================
# 데이터 로드
# ==========================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, 'data')
OUTPUT_DIR = os.path.join(BASE_DIR, 'output')
os.makedirs(OUTPUT_DIR, exist_ok=True)

customer_df    = pd.read_excel(os.path.join(DATA_DIR, 'customer_r.xlsx'))
item_df        = pd.read_excel(os.path.join(DATA_DIR, 'item_r.xlsx'))
order_df       = pd.read_excel(os.path.join(DATA_DIR, 'order_info_r.xlsx'))
reservation_df = pd.read_excel(os.path.join(DATA_DIR, 'reservation_r.xlsx'))

order_df.columns = ['ORDER_NO', 'ITEM_ID', 'RESERV_NO', 'QUANTITY', 'SALES']
item_df.columns  = ['ITEM_ID', 'ITEM_NAME', 'PRODUCT_DESC', 'CATEGORY_ID', 'PRICE']
reservation_df.columns = ['RESERV_NO', 'RESERV_DATE', 'RESERV_TIME',
                           'CUSTOMER_ID', 'BRANCH', 'VISITOR_CNT', 'CANCEL']
reservation_df['RESERV_DATE'] = pd.to_datetime(
    reservation_df['RESERV_DATE'].astype(str), format='%Y%m%d'
)
customer_df.columns = ['CUSTOMER_ID', 'CUSTOMER_NAME', 'PHONE_NUMBER', 'EMAIL',
                       'FIRST_REG_DATE', 'SEX_CODE', 'BIRTH', 'JOB', 'ZIP_CODE']
customer_df['BIRTH'] = pd.to_datetime(
    customer_df['BIRTH'].dropna().astype(int).astype(str),
    format='%Y%m%d', errors='coerce'
).reindex(customer_df.index)

sex_missing_count = customer_df['SEX_CODE'].isna().sum()
customer_df['SEX_CODE'] = customer_df['SEX_CODE'].str.upper()

order_detail = order_df.merge(item_df, on='ITEM_ID', how='left')
order_detail = order_detail.merge(
    reservation_df[['RESERV_NO', 'CUSTOMER_ID', 'RESERV_DATE', 'RESERV_TIME',
                    'BRANCH', 'VISITOR_CNT', 'CANCEL']],
    on='RESERV_NO', how='left'
)
valid_reservation_df = reservation_df[reservation_df['CANCEL'] == 'N'].copy()
order_detail = order_detail[order_detail['CANCEL'] == 'N'].copy()

analysis_end_date = valid_reservation_df['RESERV_DATE'].max()
target_days = 30

def score_quantile(series, higher_is_better=True):
    labels = [1, 2, 3, 4, 5] if higher_is_better else [5, 4, 3, 2, 1]
    ranked = series.rank(method='first')
    return pd.qcut(ranked, 5, labels=labels).astype(int)

def assign_grade_from_score(score, q40, q80):
    if score >= q80:
        return 'GOLD'
    if score >= q40:
        return 'SILVER'
    return 'BRONZE'

def build_analysis_dataset(target_days):
    baseline_date = analysis_end_date - pd.Timedelta(days=target_days)
    base_reservation_df = valid_reservation_df[
        valid_reservation_df['RESERV_DATE'] <= baseline_date
    ].copy()
    target_reservation_df = valid_reservation_df[
        valid_reservation_df['RESERV_DATE'] > baseline_date
    ].copy()
    base_order_detail = order_detail[order_detail['RESERV_DATE'] <= baseline_date].copy()

    visit_df = base_reservation_df.groupby('CUSTOMER_ID').agg(
        RECENCY=('RESERV_DATE', lambda x: (baseline_date - x.max()).days),
        FREQUENCY=('RESERV_NO', 'nunique'),
        AVG_VISITOR_CNT=('VISITOR_CNT', 'mean'),
        TOTAL_VISITOR_CNT=('VISITOR_CNT', 'sum'),
        BRANCH_DIVERSITY=('BRANCH', 'nunique'),
        DINNER_RATIO=('RESERV_TIME', lambda x: (x.astype(str) == '1800').mean())
    ).reset_index()

    order_agg_df = base_order_detail.groupby('CUSTOMER_ID').agg(
        MONETARY=('SALES', 'sum'),
        ORDER_COUNT=('ORDER_NO', 'nunique'),
        MENU_DIVERSITY=('ITEM_ID', 'nunique')
    ).reset_index()

    category_sales = base_order_detail.pivot_table(
        index='CUSTOMER_ID',
        columns='CATEGORY_ID',
        values='SALES',
        aggfunc='sum',
        fill_value=0
    )
    category_total = category_sales.sum(axis=1).replace(0, np.nan)
    category_ratio = category_sales.div(category_total, axis=0).fillna(0)
    for category in ['FOOD', 'COMBO', 'BEVERAGE']:
        if category not in category_ratio.columns:
            category_ratio[category] = 0
    category_ratio = category_ratio[['FOOD', 'COMBO', 'BEVERAGE']].rename(
        columns={
            'FOOD': 'FOOD_SALES_RATIO',
            'COMBO': 'COMBO_SALES_RATIO',
            'BEVERAGE': 'BEVERAGE_SALES_RATIO'
        }
    ).reset_index()

    rfm_df = visit_df.merge(order_agg_df, on='CUSTOMER_ID', how='left')
    rfm_df = rfm_df.merge(category_ratio, on='CUSTOMER_ID', how='left')
    fill_zero_cols = [
        'MONETARY', 'ORDER_COUNT', 'MENU_DIVERSITY',
        'FOOD_SALES_RATIO', 'COMBO_SALES_RATIO', 'BEVERAGE_SALES_RATIO'
    ]
    rfm_df[fill_zero_cols] = rfm_df[fill_zero_cols].fillna(0)

    rfm_df['R_SCORE'] = score_quantile(rfm_df['RECENCY'], higher_is_better=False)
    rfm_df['F_SCORE'] = score_quantile(rfm_df['FREQUENCY'], higher_is_better=True)
    rfm_df['M_SCORE'] = score_quantile(rfm_df['MONETARY'], higher_is_better=True)
    rfm_df['RFM_SCORE'] = rfm_df[['R_SCORE', 'F_SCORE', 'M_SCORE']].sum(axis=1)

    q40 = rfm_df['RFM_SCORE'].quantile(0.4)
    q80 = rfm_df['RFM_SCORE'].quantile(0.8)
    rfm_df['CUSTOMER_GRADE'] = rfm_df['RFM_SCORE'].apply(
        lambda score: assign_grade_from_score(score, q40, q80)
    )

    returned = target_reservation_df['CUSTOMER_ID'].unique()
    rfm_df['IS_RETURNED'] = rfm_df['CUSTOMER_ID'].isin(returned).astype(int)

    customer_df['AGE'] = baseline_date.year - customer_df['BIRTH'].dt.year
    final_df = rfm_df.merge(
        customer_df[['CUSTOMER_ID', 'SEX_CODE', 'AGE']],
        on='CUSTOMER_ID',
        how='left'
    )
    final_df['SEX_M'] = (final_df['SEX_CODE'] == 'M').astype(int)
    final_df['SEX_F'] = (final_df['SEX_CODE'] == 'F').astype(int)
    final_df['SEX_UNKNOWN'] = final_df['SEX_CODE'].isna().astype(int)
    final_df['GRADE_CODE'] = final_df['CUSTOMER_GRADE'].map({'BRONZE': 1, 'SILVER': 2, 'GOLD': 3})
    final_df['AGE'] = final_df['AGE'].fillna(final_df['AGE'].median())
    return final_df, baseline_date

# ==========================================
# 2. 가설 제기
# ==========================================
print("=== 2. 가설 제기 ===")
print("H1: 구매금액(Monetary)이 높을수록 재방문 가능성이 높다.")
print("H2: 최근성(Recency)이 낮을수록(최근 방문일수록) 재방문 가능성이 높다.")
print("H3: 방문 빈도(Frequency)가 높을수록 재방문 가능성이 높다.")
print("H4: 고객 등급(BRONZE/SILVER/GOLD)과 재방문 여부는 연관이 있다.")
print("H5: 등급별 차별화 혜택 제공 시 재방문율이 유의미하게 상승한다.\n")

# ==========================================
# 3. 검증 방법 — RFM 계산 및 상관관계 분석
# ==========================================
print("=== 3. 검증 방법 및 통계 분석 ===")
final_df, baseline_date = build_analysis_dataset(target_days)
print(f"분석 기준일: {baseline_date.date()} / 예측 대상 기간: 이후 {target_days}일")
print(f"성별 결측 고객 수: {sex_missing_count}명 (제거하지 않고 SEX_UNKNOWN 변수로 처리)")

if final_df['IS_RETURNED'].nunique() < 2:
    raise ValueError("재방문 여부 클래스가 하나뿐이라 분류 모델을 학습할 수 없습니다.")

print("\n[전처리 완료 데이터셋 - 전체]")
print(final_df[['CUSTOMER_ID', 'RECENCY', 'FREQUENCY', 'MONETARY',
                 'R_SCORE', 'F_SCORE', 'M_SCORE', 'RFM_SCORE',
                 'CUSTOMER_GRADE', 'IS_RETURNED']].to_string())
print(f"\n총 고객 수: {len(final_df)},  재방문 고객: {final_df['IS_RETURNED'].sum()}")
print("\n[등급별 고객 수]")
print(final_df['CUSTOMER_GRADE'].value_counts().reindex(['BRONZE', 'SILVER', 'GOLD']).fillna(0).astype(int))

# --- 점이연 상관계수: MONETARY, RECENCY, FREQUENCY ---
print("\n[점이연 상관계수 분석 — H1·H2·H3]")
n      = len(final_df)
df_deg = n - 2 if n > 2 else 1
t_crit = stats.t.ppf(0.95, df_deg)

for col, label in [('MONETARY', 'H1 구매금액'), ('RECENCY', 'H2 최근성'), ('FREQUENCY', 'H3 방문빈도')]:
    r_pb, p_val = stats.pointbiserialr(final_df[col], final_df['IS_RETURNED'])
    t_stat = (r_pb * np.sqrt(df_deg)) / np.sqrt(max(1 - r_pb**2, 1e-10))
    print(f"\n  {label}")
    print(f"    r_pb={r_pb:.4f}, t={t_stat:.4f}, t_crit={t_crit:.4f}, p={p_val:.6f}")
    direction = "양(+)" if r_pb > 0 else "음(-)"
    if p_val < 0.05:
        print(f"    → 연구가설 채택: {direction}의 방향성이 통계적으로 유의함")
    else:
        print(f"    → 연구가설 기각: {direction}의 방향성은 확인되었으나 통계적으로 유의하지 않음")

# --- 카이제곱 검정: 등급 ↔ 재방문 (H4) ---  ← 자유도·χ²값·p값 보강
print("\n[카이제곱 검정 — H4 등급과 재방문 연관성]")
ct = pd.crosstab(final_df['CUSTOMER_GRADE'], final_df['IS_RETURNED'])
chi2_stat, p_chi, dof, expected = stats.chi2_contingency(ct)
chi2_crit = stats.chi2.ppf(0.95, dof)
print(f"  교차표:\n{ct}")
print(f"\n  χ² value     = {chi2_stat:.4f}")
print(f"  자유도 (dof) = {dof}")
print(f"  χ² 임계값   = {chi2_crit:.4f}  (α=0.05)")
print(f"  p-value      = {p_chi:.6f}")
print(f"  기대빈도 최소값 = {expected.min():.4f}")
if (expected < 5).any():
    print("  주의: 기대빈도 5 미만 셀이 있어 카이제곱 검정 해석에 주의가 필요함")
print(f"  → 연구가설 {'채택: 등급과 재방문은 연관이 있다' if p_chi < 0.05 else '기각: 등급과 재방문 연관성이 통계적으로 유의하지 않음'}")

print("\n[재방문 기간 민감도 분석]")
sensitivity_rows = []
for days in [14, 30, 60]:
    sensitivity_df, sensitivity_baseline = build_analysis_dataset(days)
    sensitivity_rows.append({
        'TARGET_DAYS': days,
        'BASELINE_DATE': sensitivity_baseline.date(),
        'CUSTOMERS': len(sensitivity_df),
        'RETURNED': int(sensitivity_df['IS_RETURNED'].sum()),
        'RETURN_RATE': sensitivity_df['IS_RETURNED'].mean()
    })
sensitivity_df = pd.DataFrame(sensitivity_rows)
print(sensitivity_df.to_string(index=False, formatters={'RETURN_RATE': '{:.2%}'.format}))

# ==========================================
# 4. 가설 검증 결과 — ML 모델 3개 비교
# ==========================================
print("\n=== 4. 가설 검증 결과 — ML 예측 모델 ===")

features = [
    'RECENCY', 'FREQUENCY', 'MONETARY', 'RFM_SCORE', 'AGE',
    'AVG_VISITOR_CNT', 'TOTAL_VISITOR_CNT', 'BRANCH_DIVERSITY',
    'DINNER_RATIO', 'ORDER_COUNT', 'MENU_DIVERSITY',
    'FOOD_SALES_RATIO', 'COMBO_SALES_RATIO', 'BEVERAGE_SALES_RATIO',
    'SEX_M', 'SEX_F', 'SEX_UNKNOWN', 'GRADE_CODE'
]
X = final_df[features].fillna(0).astype(float)
y = final_df['IS_RETURNED']

test_size = 0.5 if len(final_df) < 5 else 0.3
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=test_size, random_state=42, stratify=y
)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# ── Model 1: Logistic Regression ─────────────────────────
print("\n[Model 1: Logistic Regression]")
logit_model = make_pipeline(
    StandardScaler(),
    LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42)
)
logit_model.fit(X_train, y_train)
y_pred_logit = logit_model.predict(X_test)
y_prob_logit = logit_model.predict_proba(X_test)[:, 1]
r2_logit     = r2_score(y_test, y_prob_logit)
f1_logit     = f1_score(y_test, y_pred_logit, zero_division=0)
mse_logit    = mean_squared_error(y_test, y_prob_logit)
cv_logit     = cross_val_score(logit_model, X, y, cv=cv, scoring='f1')
print(f"  R²  = {r2_logit:.4f}")
print(f"  F1  = {f1_logit:.4f}")
print(f"  MSE = {mse_logit:.4f}")
print(f"  CV F1 = {cv_logit.mean():.4f} ± {cv_logit.std():.4f}")
print(classification_report(y_test, y_pred_logit, zero_division=0))

# ── Model 2: Random Forest ───────────────────────────────
print("[Model 2: Random Forest]")
rf_model  = RandomForestClassifier(n_estimators=100, class_weight='balanced',
                                   random_state=42)
rf_model.fit(X_train, y_train)
y_pred_rf = rf_model.predict(X_test)
y_prob_rf = rf_model.predict_proba(X_test)[:, 1]
r2_rf     = r2_score(y_test, y_prob_rf)
f1_rf     = f1_score(y_test, y_pred_rf, zero_division=0)
mse_rf    = mean_squared_error(y_test, y_prob_rf)
cv_rf     = cross_val_score(rf_model, X, y, cv=cv, scoring='f1')
print(f"  R²  = {r2_rf:.4f}")
print(f"  F1  = {f1_rf:.4f}")
print(f"  MSE = {mse_rf:.4f}")
print(f"  CV F1 = {cv_rf.mean():.4f} ± {cv_rf.std():.4f}")
print(classification_report(y_test, y_pred_rf, zero_division=0))

# 변수 중요도 (Random Forest 기준)
importances = pd.Series(rf_model.feature_importances_, index=features).sort_values(ascending=False)
print("[변수 중요도 (Feature Importance)]")
for feat, imp in importances.items():
    print(f"  {feat}: {imp:.4f}")

# ── Model 3: Gradient Boosting ──────────────────────────
print("\n[Model 3: Gradient Boosting]")
gb_model  = GradientBoostingClassifier(n_estimators=100, learning_rate=0.1,
                                        max_depth=3, random_state=42)
gb_model.fit(X_train, y_train)
y_pred_gb = gb_model.predict(X_test)
y_prob_gb = gb_model.predict_proba(X_test)[:, 1]
r2_gb     = r2_score(y_test, y_prob_gb)
f1_gb     = f1_score(y_test, y_pred_gb, zero_division=0)
mse_gb    = mean_squared_error(y_test, y_prob_gb)
cv_gb     = cross_val_score(gb_model, X, y, cv=cv, scoring='f1')
print(f"  R²  = {r2_gb:.4f}")
print(f"  F1  = {f1_gb:.4f}")
print(f"  MSE = {mse_gb:.4f}")
print(f"  CV F1 = {cv_gb.mean():.4f} ± {cv_gb.std():.4f}")
print(classification_report(y_test, y_pred_gb, zero_division=0))

# ── 모델 비교 요약 ───────────────────────────────────────
model_result_df = pd.DataFrame({
    'MODEL': ['Logistic Regression', 'Random Forest', 'Gradient Boosting'],
    'R2': [r2_logit, r2_rf, r2_gb],
    'F1': [f1_logit, f1_rf, f1_gb],
    'CV_F1': [cv_logit.mean(), cv_rf.mean(), cv_gb.mean()],
    'MSE': [mse_logit, mse_rf, mse_gb]
})
model_lookup = {
    'Logistic Regression': logit_model,
    'Random Forest': rf_model,
    'Gradient Boosting': gb_model
}
best_model_name = model_result_df.sort_values('CV_F1', ascending=False).iloc[0]['MODEL']
best_model = model_lookup[best_model_name]

print("=" * 60)
print(f"  {'모델':<25} {'R²':>7} {'F1':>7} {'CV F1':>9}")
print("  " + "-" * 52)
print(f"  {'Logistic Regression':<25} {r2_logit:>7.4f} {f1_logit:>7.4f} {cv_logit.mean():>9.4f}")
print(f"  {'Random Forest':<25} {r2_rf:>7.4f} {f1_rf:>7.4f} {cv_rf.mean():>9.4f}")
print(f"  {'Gradient Boosting':<25} {r2_gb:>7.4f} {f1_gb:>7.4f} {cv_gb.mean():>9.4f}")
print("=" * 60)

# ── 모델 비교 시각화 ─────────────────────────────────────
fig, axes = plt.subplots(1, 4, figsize=(16, 4))
metrics = [('R2', 'R2 Score'), ('F1', 'Test F1 Score'), ('CV_F1', 'CV F1 Score'), ('MSE', 'MSE')]
colors = ['#4C78A8', '#59A14F', '#F28E2B', '#E15759']
for ax, (metric, title), color in zip(axes, metrics, colors):
    ax.bar(model_result_df['MODEL'], model_result_df[metric], color=color)
    ax.set_title(title)
    ax.tick_params(axis='x', rotation=25)
    ax.grid(axis='y', alpha=0.25)
    for i, value in enumerate(model_result_df[metric]):
        ax.text(i, value, f'{value:.3f}', ha='center', va='bottom', fontsize=9)
plt.tight_layout()
model_chart_path = os.path.join(OUTPUT_DIR, 'chart_model_comparison.png')
plt.savefig(model_chart_path, dpi=150)
plt.close()
print(f"\n모델 비교 시각화 저장: {model_chart_path}")

confusion_results = {
    'Logistic Regression': confusion_matrix(y_test, y_pred_logit, labels=[0, 1]),
    'Random Forest': confusion_matrix(y_test, y_pred_rf, labels=[0, 1]),
    'Gradient Boosting': confusion_matrix(y_test, y_pred_gb, labels=[0, 1])
}

print("\n[혼동행렬 - rows: Actual, columns: Predicted]")
for model_name, matrix in confusion_results.items():
    cm_df = pd.DataFrame(
        matrix,
        index=['Actual 0', 'Actual 1'],
        columns=['Pred 0', 'Pred 1']
    )
    print(f"\n{model_name}")
    print(cm_df)

fig, axes = plt.subplots(1, 3, figsize=(12, 4))
for ax, (model_name, matrix) in zip(axes, confusion_results.items()):
    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=['No Return', 'Return']
    )
    display.plot(ax=ax, cmap='Blues', colorbar=False, values_format='d')
    ax.set_title(model_name)
plt.tight_layout()
confusion_chart_path = os.path.join(OUTPUT_DIR, 'chart_confusion_matrix.png')
plt.savefig(confusion_chart_path, dpi=150)
plt.close()
print(f"혼동행렬 시각화 저장: {confusion_chart_path}")

# ── 분석 결과 설명 시각화 ───────────────────────────────
grade_return_rate = (
    final_df.groupby('CUSTOMER_GRADE')['IS_RETURNED']
    .mean()
    .reindex(['BRONZE', 'SILVER', 'GOLD'])
)
fig, ax = plt.subplots(figsize=(7, 4))
bars = ax.bar(grade_return_rate.index, grade_return_rate.values * 100,
              color=['#9C755F', '#BAB0AC', '#F2C94C'])
ax.set_title('RFM Grade vs 30-Day Return Rate')
ax.set_xlabel('Customer Grade')
ax.set_ylabel('Return Rate (%)')
ax.grid(axis='y', alpha=0.25)
for bar, value in zip(bars, grade_return_rate.values):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
            f'{value * 100:.1f}%', ha='center', va='bottom')
plt.tight_layout()
grade_chart_path = os.path.join(OUTPUT_DIR, 'chart_grade_return_rate.png')
plt.savefig(grade_chart_path, dpi=150)
plt.close()
print(f"등급별 재방문율 시각화 저장: {grade_chart_path}")

fig, ax = plt.subplots(figsize=(7, 4))
recency_groups = [
    final_df.loc[final_df['IS_RETURNED'] == 0, 'RECENCY'],
    final_df.loc[final_df['IS_RETURNED'] == 1, 'RECENCY']
]
ax.boxplot(recency_groups, tick_labels=['No Return', 'Return'], patch_artist=True,
           boxprops={'facecolor': '#A0CBE8'},
           medianprops={'color': '#E15759', 'linewidth': 2})
ax.set_title('Recency Distribution by 30-Day Return Status')
ax.set_xlabel('Return Status')
ax.set_ylabel('Days Since Last Visit')
ax.grid(axis='y', alpha=0.25)
plt.tight_layout()
recency_chart_path = os.path.join(OUTPUT_DIR, 'chart_recency_by_return.png')
plt.savefig(recency_chart_path, dpi=150)
plt.close()
print(f"최근성 분포 시각화 저장: {recency_chart_path}")

top_importances = importances.head(10).sort_values()
fig, ax = plt.subplots(figsize=(8, 5))
ax.barh(top_importances.index, top_importances.values, color='#4C78A8')
ax.set_title('Top 10 Feature Importances for Return Prediction')
ax.set_xlabel('Random Forest Importance')
ax.grid(axis='x', alpha=0.25)
for i, value in enumerate(top_importances.values):
    ax.text(value, i, f'{value:.3f}', va='center', ha='left', fontsize=9)
plt.tight_layout()
importance_chart_path = os.path.join(OUTPUT_DIR, 'chart_feature_importance.png')
plt.savefig(importance_chart_path, dpi=150)
plt.close()
print(f"변수 중요도 시각화 저장: {importance_chart_path}")

fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(sensitivity_df['TARGET_DAYS'], sensitivity_df['RETURN_RATE'] * 100,
        marker='o', linewidth=2, color='#59A14F')
ax.set_title('Return Rate Sensitivity by Target Window')
ax.set_xlabel('Return Target Window (Days)')
ax.set_ylabel('Return Rate (%)')
ax.set_xticks(sensitivity_df['TARGET_DAYS'])
ax.grid(alpha=0.25)
for x, y_value in zip(sensitivity_df['TARGET_DAYS'], sensitivity_df['RETURN_RATE'] * 100):
    ax.text(x, y_value, f'{y_value:.1f}%', ha='center', va='bottom')
plt.tight_layout()
sensitivity_chart_path = os.path.join(OUTPUT_DIR, 'chart_sensitivity_return_rate.png')
plt.savefig(sensitivity_chart_path, dpi=150)
plt.close()
print(f"민감도 분석 시각화 저장: {sensitivity_chart_path}")

# ==========================================
# 5. 기대효과 / 예측효과
# ==========================================
print("\n=== 5. 기대효과 및 예측효과 ===")

# 베스트 모델(CV F1 기준)으로 시뮬레이션
y_prob_best = best_model.predict_proba(X_test)[:, 1]
base_rate = y_prob_best.mean()

test_df = X_test.copy()
test_df['GRADE_CODE']     = final_df.loc[X_test.index, 'GRADE_CODE'].values
test_df['CUSTOMER_GRADE'] = final_df.loc[X_test.index, 'CUSTOMER_GRADE'].values
test_df['PRED_PROBA']     = y_prob_best

print(f"[등급별 기존 예측 재방문율 ({best_model_name} 기준)]")
for grade, code in [('BRONZE', 1), ('SILVER', 2), ('GOLD', 3)]:
    mask = test_df['GRADE_CODE'] == code
    if mask.sum() > 0:
        rate = test_df.loc[mask, 'PRED_PROBA'].mean()
        print(f"  {grade}: {rate * 100:.2f}%  (n={mask.sum()})")

# 혜택 시뮬레이션
X_sim = X_test.copy()
X_sim.loc[X_sim['GRADE_CODE'] >= 2, 'RECENCY']  *= 0.8
X_sim.loc[X_sim['GRADE_CODE'] >= 2, 'MONETARY'] *= 1.15
sim_proba = best_model.predict_proba(X_sim)[:, 1]
sim_rate  = sim_proba.mean()

test_df['SIM_PROBA'] = sim_proba

print("\n[등급별 혜택 적용 후 예측 재방문율]")
for grade, code in [('BRONZE', 1), ('SILVER', 2), ('GOLD', 3)]:
    mask = test_df['GRADE_CODE'] == code
    if mask.sum() > 0:
        before = test_df.loc[mask, 'PRED_PROBA'].mean()
        after  = test_df.loc[mask, 'SIM_PROBA'].mean()
        delta = (after - before) * 100
        print(f"  {grade}: {before*100:.2f}% → {after*100:.2f}%  "
              f"({delta:+.2f}%p)")

print(f"\n  전체 평균: {base_rate*100:.2f}% → {sim_rate*100:.2f}%  "
      f"({(sim_rate-base_rate)*100:+.2f}%p)")
print("\n  H5 결론: 등급제 혜택 효과는 가정 기반 시나리오이며, 등급별로 상승/하락이 다르게 나타나 실제 A/B 테스트 검증이 필요함")

benefit_rows = []
for grade, code in [('BRONZE', 1), ('SILVER', 2), ('GOLD', 3)]:
    mask = test_df['GRADE_CODE'] == code
    if mask.sum() > 0:
        benefit_rows.append({
            'GRADE': grade,
            'Before': test_df.loc[mask, 'PRED_PROBA'].mean() * 100,
            'After': test_df.loc[mask, 'SIM_PROBA'].mean() * 100
        })
benefit_df = pd.DataFrame(benefit_rows)

fig, ax = plt.subplots(figsize=(8, 4))
x = np.arange(len(benefit_df))
width = 0.36
before_bars = ax.bar(x - width / 2, benefit_df['Before'], width,
                     label='Before Benefit Scenario', color='#4C78A8')
after_bars = ax.bar(x + width / 2, benefit_df['After'], width,
                    label='After Benefit Scenario', color='#F28E2B')
ax.set_title('Predicted Return Rate Before and After Benefit Scenario')
ax.set_xlabel('Customer Grade')
ax.set_ylabel('Predicted Return Rate (%)')
ax.set_xticks(x)
ax.set_xticklabels(benefit_df['GRADE'])
ax.legend()
ax.grid(axis='y', alpha=0.25)
for bars in [before_bars, after_bars]:
    for bar in bars:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                f'{bar.get_height():.1f}%', ha='center', va='bottom', fontsize=9)
plt.tight_layout()
benefit_chart_path = os.path.join(OUTPUT_DIR, 'chart_benefit_simulation.png')
plt.savefig(benefit_chart_path, dpi=150)
plt.close()
print(f"혜택 시뮬레이션 시각화 저장: {benefit_chart_path}")

# ==========================================
# 6. 한계점 및 향후 개선
# ==========================================
print("\n=== 6. 한계점 및 향후 개선 ===")
print("""
[한계점]
  1. 데이터 규모: 표본 수가 크지 않아 ML 일반화 성능에 한계가 있음
  2. 혜택 시뮬레이션 가정: RECENCY 20% 단축·MONETARY 15% 증가는 
     실제 혜택 효과를 단순 가정한 수치로, 실증 근거 부족
  3. 추가 변수를 일부 반영했지만 계절성, 프로모션 이벤트, 경쟁업체, 날씨 등 외부 변수는 미포함
  4. 등급 기준은 RFM 점수 기반으로 개선했지만, BRONZE/SILVER/GOLD 구간은 40/80 분위수 기준이므로
     실제 업종 수익성에 맞는 최적 등급 기준은 추가 검증 필요
  5. 14/30/60일 민감도 분석을 추가했지만, 기간별 결론 차이가 있을 수 있어 단일 기준 결론은 주의 필요
  6. 성별 결측값은 표본 손실을 줄이기 위해 별도 변수(SEX_UNKNOWN)로 처리했지만,
     결측 발생이 무작위가 아닐 경우 성별 변수 해석에 편향 가능성이 있음
  7. 교차검증을 추가했지만 표본 자체가 작아 CV F1 변동성이 클 수 있음

[향후 개선 방향]
  1. 데이터 확대: 6개월~1년치 추가 수집으로 모델 안정성 향상
  2. A/B 테스트: 실제 등급 혜택 적용 그룹과 미적용 그룹 비교 실험
  3. 개인화 추천: 고객별 메뉴 선호도·방문 시간대·지점 선호도를 더 세분화
  4. 모델 고도화: XGBoost, LightGBM 등 추가 비교와 하이퍼파라미터 튜닝
""")
