# QUANTIX Project

**كوانتكس — من القياس إلى القرار.**
نظام رف ذكي يراقب المخزون لحظياً عبر حساسات الوزن، ويحلّل الطلب، ويقترح متى تطلب وكم تطلب (ROP · EOQ).

**QUANTIX — From measurement to decision.**
A smart-shelf system that monitors inventory in real time through embedded weight sensing, analyzes demand, and recommends when and how much to reorder.

- **Interactive portfolio:** https://ch22kvcwf9-hue.github.io/Quantix-Project/
- **Quantix OS (operations platform):** https://ch22kvcwf9-hue.github.io/Quantix-Project/platform/
- **Project files (poster, slides, report):** https://drive.google.com/drive/folders/1gF06xsQZx03IZ5_NegDMlBI89t9MWyU4

Senior Design Project · Industrial Engineering · Jazan University

---

## Quantix OS

منصة قرارات تشغيلية: تكشف الاختناق، تحلل أسباب التوقف، وتحسب ترتيب الطلبات الأمثل. البيانات الحالية **محاكاة** لمصنع افتراضي.

An operations decision platform following DMAIC: OEE and bottleneck detection, Pareto, SPC, optimal order sequencing (CP-SAT), a Monte Carlo stress test that picks a plan able to withstand breakdowns, and multi-item inventory control (ROP, order quantities under a capital limit) fed by the Quantix smart-shelf weight. The bundled data is **simulated**.

```bash
pip install -r requirements.txt
python -m quantix_os.build     # analyse data/*.csv -> platform/index.html
python -m pytest               # tests, including a brute-force check of the optimiser
```

Edit `platform/template.html`, not the generated `platform/index.html`. To analyse a real line, replace the files in `data/` keeping the same columns; the painting station (`paint`), its 35-minute colour change and the thickness limits are set at the top of `quantix_os/build.py`. `python -m quantix_os.sample` restores the simulated data.

**Model assumptions:** every order visits all stations in the same sequence; stations run continuously in working hours; first priority is total lateness, second is finish time; processing times use each station's measured efficiency. In the stress test, the mean repair time (45 min) and working-time variation (8%) are assumptions set in `quantix_os/simulate.py`. The stock check against open orders covers paint only, and the stress test does not include delays from late material.
