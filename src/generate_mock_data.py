import pandas as pd
import random
from datetime import datetime, timedelta

# -----------------------------
# 1. CUSTOMER DATA
# -----------------------------
num_customers = 100

customers = []
for i in range(1, num_customers + 1):
    customers.append({
        "customer_id": i,
        "age": random.randint(18, 60),
        "gender": random.choice(["Male", "Female"]),
        "location": random.choice(["Delhi", "Mumbai", "Bangalore", "Chandigarh", "Pune"]),
        "signup_date": datetime.now() - timedelta(days=random.randint(30, 900))
    })

customer_df = pd.DataFrame(customers)
customer_df.to_csv("data/raw/customer_data.csv", index=False)

# -----------------------------
# 2. SALES DATA
# -----------------------------
num_orders = 300

sales = []
for i in range(1, num_orders + 1):
    quantity = random.randint(1, 5)
    price = random.randint(500, 5000)

    sales.append({
        "order_id": i,
        "order_date": datetime.now() - timedelta(days=random.randint(1, 365)),
        "customer_id": random.randint(1, num_customers),
        "product_id": random.randint(1, 20),
        "quantity": quantity,
        "price": price,
        "total_amount": quantity * price
    })

sales_df = pd.DataFrame(sales)
sales_df.to_csv("data/raw/sales_data.csv", index=False)

# -----------------------------
# 3. REVIEWS DATA (NLP DATA)
# -----------------------------
reviews_text = [
    "Great product and fast delivery",
    "Very bad quality, not satisfied",
    "Excellent experience, highly recommend",
    "Delivery was late and packaging was poor",
    "Worth the money",
    "Terrible customer service",
    "Amazing quality, will buy again",
    "Not as described, disappointed"
]

reviews = []
for i in range(1, 201):
    reviews.append({
        "review_id": i,
        "customer_id": random.randint(1, num_customers),
        "product_id": random.randint(1, 20),
        "review_text": random.choice(reviews_text),
        "rating": random.randint(1, 5),
        "review_date": datetime.now() - timedelta(days=random.randint(1, 365))
    })

reviews_df = pd.DataFrame(reviews)
reviews_df.to_csv("data/raw/reviews_data.csv", index=False)

print("Mock datasets created successfully!")
