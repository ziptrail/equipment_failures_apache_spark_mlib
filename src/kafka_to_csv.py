import argparse, os, shutil
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, from_json
from pyspark.sql.types import StructType, StructField, IntegerType, StringType, DoubleType

SCHEMAS = {
    'telemetry': StructType([StructField('machineID', IntegerType()), StructField('datetime', StringType()), StructField('volt', DoubleType()), StructField('rotate', DoubleType()), StructField('pressure', DoubleType()), StructField('vibration', DoubleType())]),
    'errors': StructType([StructField('machineID', IntegerType()), StructField('datetime', StringType()), StructField('errorID', StringType())]),
    'failures': StructType([StructField('machineID', IntegerType()), StructField('datetime', StringType())]),
    'maint': StructType([StructField('machineID', IntegerType()), StructField('datetime', StringType()), StructField('comp', StringType())]),
    'machines': StructType([StructField('machineID', IntegerType()), StructField('model', StringType()), StructField('age', IntegerType())]),
}

OUTPUT = {
    'telemetry': 'PdM_telemetry.csv',
    'errors':    'PdM_errors.csv',
    'failures':  'PdM_failures.csv',
    'maint':     'PdM_maint.csv',
    'machines':  'PdM_machines.csv',
}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--brokers', default='192.168.0.188:9092')
    args = ap.parse_args()

    spark = (SparkSession.builder.appName('KafkaToCSV').master('local[2]')
             .config('spark.driver.memory', '2g').getOrCreate())
    spark.sparkContext.setLogLevel('WARN')

    raw_dir = '/home/student/pdm_project/data/raw'
    os.makedirs(raw_dir, exist_ok=True)

    for kind, schema in SCHEMAS.items():
        topic = f'clean_{kind}'
        print(f'\nЧитаем {topic}...', flush=True)
        
        df = (spark.read.format('kafka')
              .option('kafka.bootstrap.servers', args.brokers)
              .option('subscribe', topic)
              .option('startingOffsets', 'earliest')
              .option('endingOffsets', 'latest')
              .load())
              
        parsed = (df.select(from_json(col('value').cast('string'), schema).alias('d')).select('d.*')).dropDuplicates()
        n = parsed.count()

        if n == 0:
            print(f'  В топике {topic} нет данных! Пропускаем...', flush=True)
            continue

        print(f'  Прочитано {n} строк. Вот пример данных:')
        parsed.show(3, truncate=False)

        out_file = os.path.join(raw_dir, OUTPUT[kind])
        tmp_path = out_file + '_tmp'
        tmp_uri = "file://" + tmp_path

        if os.path.exists(tmp_path):
            shutil.rmtree(tmp_path)

        try:
            (parsed.coalesce(1)
                   .write.mode('overwrite')
                   .option('header', True)
                   .csv(tmp_uri))
        except Exception as e:
            print(f'  ОШИБКА ЗАПИСИ: {e}')
            continue

        if os.path.exists(tmp_path):
            files = [f for f in os.listdir(tmp_path) if f.startswith('part-')]
            if files:
                shutil.move(os.path.join(tmp_path, files[0]), out_file)
                shutil.rmtree(tmp_path)
                print(f'  УСПЕХ: {n} строк сохранено в {out_file}', flush=True)
            else:
                print(f'  ОШИБКА: Spark создал папку, но не создал part-файл.', flush=True)
        else:
            print(f'  ОШИБКА: Spark вообще не создал папку {tmp_path}', flush=True)

    spark.stop()
    print('\nВСЁ ГОТОВО', flush=True)

if __name__ == '__main__':
    main()