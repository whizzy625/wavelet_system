from data_module import DataConfig, get_or_create_data

def main():
    cfg = DataConfig()
    df = get_or_create_data(cfg)

    print("Rows:", len(df))
    print("Date range:", df["date"].min(), "->", df["date"].max())
    print(df.head())
    print(df.tail())

if __name__ == "__main__":
    main()
