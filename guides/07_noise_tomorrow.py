"""Can a model forecast tomorrow's noise levels?

Status: outline. The data loading below runs; the model part is not written yet.

Question: forecast the next 24 hourly A-weighted noise levels at a street sensor.

Data: this needs the `env` table of an Asense Environmental Sensor. ASENSE00000005 has
none, so on its export the loader says so and stops. Point ASENSE_DATA at an
environmental sensor's export to run it. The levels are read from `extra_json`
(spl_avg_dba, or legacy spl_avg_uv / 100) and energy-averaged per hour.

Plan: Chronos-2 and TOTO 2 zero-shot, context 14 days; baseline: the same hour one week
earlier. MAE in dB(A) per hour of the day, and over the whole day.
"""
import duckdb

from _data import DATA, files


def hourly_noise():
    if not (DATA / "env").is_dir():
        return None
    return duckdb.sql(f"""
        select time_bucket(interval 1 hour, make_timestamp(time * 1000)) as hour,
               10 * log10(avg(pow(10, coalesce(try_cast(json_extract_string(extra_json, '$.spl_avg_dba') as double),
                                               try_cast(json_extract_string(extra_json, '$.spl_avg_uv') as double) / 100) / 10))) as dba
        from read_parquet({files("env")!r}) where time > 1.6e12 group by all order by hour
    """).df()


if __name__ == "__main__":
    df = hourly_noise()
    if df is None:
        print("This export has no `env` table; point ASENSE_DATA at an Environmental Sensor export.")
    else:
        print(f"{len(df)} hourly noise levels, {df['hour'].min()} to {df['hour'].max()}")
