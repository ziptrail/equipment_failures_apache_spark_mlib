import argparse, csv, json, time, os
from datetime import datetime
from confluent_kafka import Producer

DATA_DIR = "data/original"
TOPIC_MAP = {
    'telemetry': 'student34691_kochelaev_raw_telemetry',
    'errors':    'student34691_kochelaev_raw_errors',
    'failures':  'student34691_kochelaev_raw_failures',
    'maint':     'student34691_kochelaev_raw_maint',
    'machines':  'student34691_kochelaev_raw_machines',
}
#TOPIC_MAP = {
#    'telemetry': 'raw_telemetry',
#    'errors':    'raw_errors',
#    'failures':  'raw_failures',
#    'maint':     'raw_maint',
#    'machines':  'raw_machines',
#}

#conf = {'bootstrap.servers': 'localhost:9092'}
conf = {'bootstrap.servers': '192.168.0.188:9092', 'queue.buffering.max.messages': 1000000, 'queue.buffering.max.kbytes': 1048576}
producer = Producer(conf)

def read_telemetry():
    with open(os.path.join(DATA_DIR, "PdM_telemetry.csv"), newline='') as f:
        for r in csv.DictReader(f):
            yield (r['datetime'], 'telemetry', {
                'machineID': int(r['machineID']), 'datetime': r['datetime'],
                'volt': float(r['volt']), 'rotate': float(r['rotate']),
                'pressure': float(r['pressure']), 'vibration': float(r['vibration']),
            })

def read_errors():
    with open(os.path.join(DATA_DIR, "PdM_errors.csv"), newline='') as f:
        for r in csv.DictReader(f):
            yield (r['datetime'], 'errors', {
                'machineID': int(r['machineID']), 'datetime': r['datetime'],
                'errorID': r['errorID'],
            })

def read_failures():
    with open(os.path.join(DATA_DIR, "PdM_failures.csv"), newline='') as f:
        for r in csv.DictReader(f):
            yield (r['datetime'], 'failures', {
                'machineID': int(r['machineID']), 'datetime': r['datetime'],
            })

def read_maint():
    with open(os.path.join(DATA_DIR, "PdM_maint.csv"), newline='') as f:
        for r in csv.DictReader(f):
            yield (r['datetime'], 'maint', {
                'machineID': int(r['machineID']), 'datetime': r['datetime'],
                'comp': r['comp'],
            })

def read_machines():
    with open(os.path.join(DATA_DIR, "PdM_machines.csv"), newline='') as f:
        for r in csv.DictReader(f):
            yield ('2015-01-01 00:00:00', 'machines', {
                'machineID': int(r['machineID']), 'model': r['model'],
                'age': int(r['age']),
            })

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--speed', type=float, default=0, help='0=без пауз; 86400=сутки за 1 сек')
    ap.add_argument('--max-events', type=int, default=0)
    args = ap.parse_args()

    print('Загружаем 5 CSV в память...', flush=True)
    events = []
    for reader in (read_machines, read_telemetry, read_errors, read_failures, read_maint):
        events.extend(reader())

    print(f'  Всего {len(events)} событий, сортируем по времени...', flush=True)
    events.sort(key=lambda x: (x[0], x[1]))
    if args.max_events:
        events = events[:args.max_events]

    print(f'  На отправку: {len(events)}', flush=True)
    t0 = time.time(); last_ts = None

    for i, (ts_str, kind, payload) in enumerate(events):
        if args.speed > 0 and last_ts is not None:
            dt = (datetime.strptime(ts_str, '%Y-%m-%d %H:%M:%S') - datetime.strptime(last_ts, '%Y-%m-%d %H:%M:%S')).total_seconds()
            real_dt = dt / args.speed
            if 0 < real_dt < 2.0: time.sleep(real_dt)
        last_ts = ts_str
        
        producer.produce(TOPIC_MAP[kind], json.dumps(payload, ensure_ascii=False).encode('utf-8'))
        producer.poll(0)
        
        if (i + 1) % 10000 == 0:
            print(f'  [{i+1:>7}] {(i+1)/(time.time()-t0):>6.0f} msg/s', flush=True)

    producer.flush()
    print(f'ГОТОВО: {len(events)} за {time.time()-t0:.1f}с', flush=True)

if __name__ == '__main__':
    main()