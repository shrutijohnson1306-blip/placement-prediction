import pandas as pd

# Load enriched dataset
df = pd.read_csv("data/placement_with_probabilities.csv")

# Name of table
table_name = "placement_predictions"

# Generate DROP + CREATE TABLE SQL
create_table = f"""
DROP TABLE IF EXISTS {table_name};

CREATE TABLE {table_name} (
    sl_no INT,
    gender TEXT,
    ssc_p FLOAT,
    ssc_b TEXT,
    hsc_p FLOAT,
    hsc_b TEXT,
    hsc_s TEXT,
    degree_p FLOAT,
    degree_t TEXT,
    workex TEXT,
    etest_p FLOAT,
    specialisation TEXT,
    mba_p FLOAT,
    status TEXT,
    salary FLOAT,
    placement_probability FLOAT,
    predicted_status INT
);
"""

# Generate INSERT statements
inserts = []
for _, row in df.iterrows():
    values = []
    for val in row:
        if pd.isna(val):  # Handle NULLs
            values.append("NULL")
        elif isinstance(val, str):  # Quote strings
            values.append(f"'{val.replace("'", "''")}'")  # escape single quotes
        else:
            values.append(str(val))
    query = f"INSERT INTO {table_name} ({', '.join(df.columns)}) VALUES ({', '.join(values)});"
    inserts.append(query)

# Save SQL script
with open("data/placement_inserts.sql", "w", encoding="utf-8") as f:
    f.write(create_table + "\n" + "\n".join(inserts))

print("✅ SQL script saved: data/placement_inserts.sql")

