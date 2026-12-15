"""USB UART client. Model inference, L2 normalization and cosine run on ESP32-S3."""
import argparse,json,time,zlib
from pathlib import Path
import serial

class Board:
    def __init__(self,port='COM4',log=None):
        self.serial=serial.Serial(port=None,baudrate=921600,timeout=.2,write_timeout=10)
        self.serial.port=port;self.serial.dtr=False;self.serial.rts=False;self.serial.open()
        self.log=log
    def close(self):self.serial.close()
    def send(self,text):self.serial.write((text+'\n').encode('ascii'));self.serial.flush()
    def event(self,expected,timeout=45):
        end=time.perf_counter()+timeout
        while time.perf_counter()<end:
            line=self.serial.readline().decode('utf-8',errors='replace').strip()
            if not line:continue
            if self.log:
                self.log.write(json.dumps({'host_time_ns':time.time_ns(),'line':line},ensure_ascii=False)+'\n');self.log.flush()
            if line.startswith('E ('):raise RuntimeError('ESP-DL runtime error: '+line)
            if not line.startswith('{'):continue
            try:r=json.loads(line)
            except json.JSONDecodeError:continue
            if r.get('event')=='error':raise RuntimeError(r.get('error',str(r)))
            if r.get('event')==expected:return r
        raise TimeoutError('waiting for '+expected)
    def status(self):self.serial.reset_input_buffer();self.send('STATUS');return self.event('status')
    def debug(self,value):self.send('DEBUG '+str(int(value)));return self.event('status')
    def image(self,operation,sample_id,crop):
        assert operation in ('ENROLL','COSINE') and len(crop)==37632
        assert sample_id.isascii() and ' ' not in sample_id and len(sample_id)<=39
        self.serial.reset_input_buffer();start=time.perf_counter_ns();crc=zlib.crc32(crop)
        self.send(f'{operation} {sample_id} {len(crop)} {crc:08x}')
        self.event('ready_for_image');self.serial.write(crop);self.serial.flush()
        r=self.event('result');r['host_round_trip_ms']=(time.perf_counter_ns()-start)/1e6
        if int(r['image_crc32'])!=crc:raise ValueError('result CRC mismatch')
        return r

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--port',default='COM4')
    p.add_argument('--reference',type=Path);p.add_argument('--probe',type=Path)
    a=p.parse_args();b=Board(a.port)
    try:
        print(json.dumps(b.status(),indent=2))
        if a.reference:
            print(json.dumps(b.image('ENROLL','reference',a.reference.read_bytes()),indent=2))
        if a.probe:print(json.dumps(b.image('COSINE','probe',a.probe.read_bytes()),indent=2))
    finally:b.close()
if __name__=='__main__':main()
