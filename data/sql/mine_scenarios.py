from pathlib import Path
import duckdb

VAL_GLOB = "dataset/val/*/scenario_*.parquet"
OUT_CSV = Path("data/sql/val_high_interaction.csv")


def main() -> None:
    con = duckdb.connect()

    # 1. Inspect schema on a single file
    print("=== Parquet Schema ===")
    schema_df = con.execute(
        f"DESCRIBE SELECT * FROM read_parquet('{VAL_GLOB}', union_by_name=True) LIMIT 1"
    ).df()
    print(schema_df[["column_name", "column_type"]].to_string(index=False))

    # 2. Mine high-interaction / high-speed scenarios
    query = f"""
        SELECT
            scenario_id,
            city,
            COUNT(DISTINCT track_id) AS num_agents,
            COUNT(DISTINCT CASE WHEN object_category = 3 THEN track_id END) AS num_focal,
            ROUND(MAX(SQRT(velocity_x * velocity_x + velocity_y * velocity_y)), 2) AS max_speed_mps,
            MIN(timestep) AS t_min,
            MAX(timestep) AS t_max
        FROM read_parquet('{VAL_GLOB}')
        WHERE observed = true
        GROUP BY scenario_id, city
        HAVING num_agents >= 15 AND max_speed_mps >= 8.0
        ORDER BY num_agents DESC, max_speed_mps DESC
        LIMIT 500
    """

    print("\n=== Running DuckDB Mining Query on val split ===")
    df = con.execute(query).df()
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_CSV, index=False)

    print(f"Saved {len(df)} high-interaction scenarios to: {OUT_CSV}")
    print("\nTop 10 scenarios:")
    print(df.head(10).to_string(index=False))


if __name__ == "__main__":
    main()