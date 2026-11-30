from pathlib import Path
import numpy as np
import pandas as pd

p = Path(__file__).resolve().parent / "orders.csv"
orders = pd.read_csv(p if p.exists() else Path("orders.csv"))

# Задача 7 (df1)
df1 = orders.assign(
    client_clean=lambda d: d["client"].astype(str).str.strip().str.title(),
    city_clean=lambda d: d["city"].astype(str).str.strip().str.title(),
    category_clean=lambda d: d["category"].astype(str).str.replace(r"\s+", "", regex=True).str.lower(),
    product_clean=lambda d: d["product"].astype(str).str.replace(r"\s+", "", regex=True).str.upper(),
    revenue=lambda d: (d["qty"] * d["price"] * (1 - d["discount"])).round(2),
)

# Задача 8 (df2)
df2 = (
    df1.assign(
        revenue_rank=lambda d: d["revenue"].rank(method="dense", ascending=False).astype("Int64"),
        _dt=lambda d: pd.to_datetime(d["order_date"], errors="coerce"),
    )
    .sort_values(["revenue", "_dt"], ascending=[False, True], kind="mergesort")
    .drop(columns="_dt")
    .reset_index(drop=True)
)

# Задача 9 (df3)
dt = pd.to_datetime(df2["order_date"])
df3 = df2.assign(
    order_date=dt,
    order_year=dt.dt.year,
    order_month=dt.dt.month,
    order_quarter=dt.dt.quarter,
    order_weekday=dt.dt.day_name(),
    is_weekend=dt.dt.day_of_week.isin([5, 6]),
    delivery_date=lambda d: dt + pd.to_timedelta(d["delivery_days"], unit="D"),
    days_to_month_end=(dt + pd.offsets.MonthEnd(0) - dt).dt.days,
)

# Задача 10 (df4)
dup_cols = ["client_clean", "order_date", "product_clean"]
df4 = (
    df3.assign(duplicate_group_flag=lambda d: d.duplicated(subset=dup_cols, keep=False))
    .sort_values("revenue", ascending=False, kind="mergesort")
    .drop_duplicates(subset=dup_cols, keep="first")
    .sort_values("order_id", ascending=True, kind="mergesort")
    .reset_index(drop=True)
)

# Задача 11 (df5)
status_map = {"new": "новый", "paid": "оплачен", "shipped": "отправлен", "cancelled": "отменён", "returned": "возврат"}
df5 = df4.assign(
    revenue_segment=lambda d: pd.cut(d["revenue"], [0, 1000, 5000, 20000, np.inf], labels=["low", "medium", "high", "vip"], right=False, include_lowest=True),
    status_ru=lambda d: d["status"].astype(str).str.strip().str.lower().map(status_map),
    promo_used=lambda d: d["promo_code"].fillna("NO_PROMO").astype(str).str.strip() != "NO_PROMO",
)

# Задача 12 (df6)
st = df5["status"].astype(str).str.strip().str.lower()
df6 = df5.assign(
    priority=np.select(
        [st.isin(["cancelled", "returned"]), (df5["revenue"] >= 20000) & (df5["delivery_days"] <= 3), df5["revenue"] >= 5000],
        ["archive", "A", "B"],
        default="C",
    ),
    manager_email=lambda d: d["manager"].astype(str).str.strip().str.lower().str.replace(r"\s+", ".", regex=True) + "@shop.ru",
    final_comment=lambda d: d["client_clean"].astype(str) + ": " + d["priority"].astype(str) + ", " + d["revenue_segment"].astype(str),
)

out = Path(__file__).resolve().parent / "orders_final.csv"
df6.to_csv(out, index=False)
print("Файл сохранён:", out)