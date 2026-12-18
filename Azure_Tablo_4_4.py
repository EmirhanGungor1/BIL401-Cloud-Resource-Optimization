"""BİL401, Tablo 4.4 / 18 Aralık 2026. Python 3.12, standart kütüphane.
Azure Public Dataset V2 kaynağı: https://github.com/Azure/AzurePublicDataset
Başlıksız vmtable.csv.gz ile aynı dizinde: python Azure_Tablo_4_4.py
Girdi sütunları (0 tabanlı): 3 ve 4 zaman (s), 5 maxcpu (%),
7 p95maxcpu (%), 9 çekirdek sınıfı. Süresi pozitif kayıtlar alınır.
>24 sınıfı, ana analizle tutarlılık için 24 * 1.33 ile temsil edilir.
Çıktı sırasıyla ek pay, küçülen VM sayısı, geçmiş tepe talebi önerilen
boyutu aşan VM sayısı, bunların küçülenler içindeki payı (%),
azalan çekirdek-saat oranı (%) ve 30 günlük tahmini farktır (USD).
Aşım oranı, gelecekteki ihlal sıklığını göstermez.
"""
from collections import Counter
from bisect import bisect_left
import gzip
D=Counter()
for line in gzip.open('vmtable.csv.gz'):
 a=line.split(b',');dt=int(a[4])-int(a[3])
 if dt<=0:continue
 p=float(a[7])/100;peak=float(a[5])/100
 for h in [0,.1,.2,.3,.5]:
  b=[2,4,8,24,24*1.33];c=b[-1] if a[9]==b'>24' else int(a[9])
  new=min(c,b[min(4,bisect_left(b,c*p*(1+h)/.6-1e-12))])
  D[h,'t']+=dt*c;D[h,'d']+=dt*(c-new)
  if new<c:
   D[h,'n']+=1
   if c*peak>new+1e-9:D[h,'x']+=1
for h in [0,.1,.2,.3,.5]:print(h,D[h,'n'],D[h,'x'],100*D[h,'x']/D[h,'n'],100*D[h,'d']/D[h,'t'],D[h,'d']/3600*.048)

