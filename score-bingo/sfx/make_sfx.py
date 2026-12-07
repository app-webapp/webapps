"""下一桁ビンゴ用の効果音をオフラインで合成する（外部音源なし・ライセンスフリー）"""
import numpy as np
from scipy.signal import butter, sosfilt, fftconvolve
from scipy.io import wavfile
import subprocess, os, sys

SR = 44100
rng = np.random.default_rng(7)
OUT = sys.argv[1] if len(sys.argv) > 1 else '.'

def t_(dur): return np.arange(int(dur * SR)) / SR
def midi(n): return 440.0 * 2 ** ((n - 69) / 12)

def adsr(n, a=.005, d=.1, s=.6, r=.2, hold=None):
    a_, d_, r_ = int(a*SR), int(d*SR), int(r*SR)
    hold_ = n - a_ - d_ - r_ if hold is None else int(hold*SR)
    hold_ = max(hold_, 0)
    e = np.concatenate([np.linspace(0, 1, a_, False), np.linspace(1, s, d_, False), np.full(hold_, s), np.linspace(s, 0, r_)])
    return np.pad(e, (0, max(0, n - len(e))))[:n]

def lp(x, f, order=2):
    return sosfilt(butter(order, min(f, SR/2*0.95) / (SR/2), 'low', output='sos'), x)
def hp(x, f, order=2):
    return sosfilt(butter(order, f / (SR/2), 'high', output='sos'), x)
def bp(x, lo, hi, order=2):
    return sosfilt(butter(order, [lo/(SR/2), min(hi, SR/2*0.95)/(SR/2)], 'band', output='sos'), x)

def place(buf, sig, at):
    i = int(at * SR)
    if sig.ndim == 1: sig = np.stack([sig, sig], 1)
    end = min(len(buf), i + len(sig)); buf[i:end] += sig[:end-i]

def pan(x, p):  # p: -1..1
    l, r = np.cos((p+1)*np.pi/4), np.sin((p+1)*np.pi/4)
    return np.stack([x*l, x*r], 1)

# ---------- 音源 ----------
def bell(f, dur=1.2, vol=.5, bright=1.0):
    t = t_(dur)
    idx = 2.4 * bright * np.exp(-t * 6)
    mod = np.sin(2*np.pi*f*3.5*t) * idx
    car = np.sin(2*np.pi*f*t + mod)
    part = .35*np.sin(2*np.pi*f*2.0*t)*np.exp(-t*7) + .2*np.sin(2*np.pi*f*4.2*t)*np.exp(-t*12)
    return (car*np.exp(-t*3.2) + part) * vol * adsr(len(t), .002, .05, 1, .05)

def pluck(f, dur=1.0, vol=.5, damp=.996):
    n = int(dur*SR); p = max(2, int(SR/f))
    buf = rng.uniform(-1, 1, p); buf = lp(buf, 6000)
    out = np.zeros(n); b = buf.copy()
    for i in range(n):
        out[i] = b[i % p]
        b[i % p] = damp * .5 * (b[i % p] + b[(i+1) % p])
    return out * vol * adsr(n, .001, .02, 1, .08)

def marimba(f, dur=.35, vol=.5):
    t = t_(dur)
    x = np.sin(2*np.pi*f*t)*np.exp(-t*14) + .4*np.sin(2*np.pi*f*4*t)*np.exp(-t*40) + .15*np.sin(2*np.pi*f*9.9*t)*np.exp(-t*80)
    return x * vol * adsr(len(t), .001, .02, 1, .03)

def saw(f, t, detune=0.0):
    # 帯域制限ノコギリ波（加算合成）
    x = np.zeros_like(t); ff = f * (1 + detune)
    for k in range(1, int((SR/2) / ff)):
        x += np.sin(2*np.pi*k*ff*t + k) / k
    return x * (2/np.pi)

def brass(f, dur, vol=.4, attack=.03, bite=1.0):
    t = t_(dur)
    vib = 1 + .004*np.sin(2*np.pi*5.5*t) * np.clip((t-.15)/.2, 0, 1)
    x = sum(saw(f, t*vib, d) for d in (-.006, 0, .007)) / 3
    # フィルターエンベロープ（金管の「パァッ」）
    n = len(t); out = np.zeros(n); seg = 512
    cut = 800 + 5200*bite*np.exp(-t*4) + 1400
    for i in range(0, n, seg):
        out[i:i+seg] = lp(x[max(0, i-2048):i+seg], cut[i])[-len(x[i:i+seg]):]
    return out * vol * adsr(n, attack, .12, .75, .18)

def noise(dur): return rng.uniform(-1, 1, int(dur*SR))

def crash(dur=2.0, vol=.35):
    t = t_(dur); x = hp(noise(dur), 4000, 4) + .5*bp(noise(dur), 2500, 9000)
    return x * np.exp(-t*2.2) * vol * adsr(len(t), .001, .01, 1, .1)

def timpani(f=82, dur=1.0, vol=.7):
    t = t_(dur); fr = f * (1 + .15*np.exp(-t*30))
    ph = 2*np.pi*np.cumsum(fr)/SR
    x = np.sin(ph)*np.exp(-t*3.5) + .3*np.sin(ph*1.5)*np.exp(-t*5) + .15*lp(noise(dur), 400)*np.exp(-t*20)
    return x * vol

def kick(vol=.8):
    t = t_(.35); fr = 50 + 120*np.exp(-t*35)
    return np.sin(2*np.pi*np.cumsum(fr)/SR) * np.exp(-t*9) * vol

def riser(dur=.45, vol=.35):
    t = t_(dur); x = noise(dur); out = np.zeros_like(x); seg = 256
    for i in range(0, len(x), seg):
        c = 400 + 7000*(i/len(x))**2
        out[i:i+seg] = bp(x[max(0, i-1024):i+seg], c*.7, c*1.4)[-len(x[i:i+seg]):]
    tone_ = np.sin(2*np.pi*np.cumsum(300 + 900*(t/dur)**2)/SR) * .25
    return (out + tone_) * vol * (t/dur)**1.5

def shimmer(dur=1.2, base=88, vol=.18, n=10):
    out = np.zeros((int(dur*SR), 2))
    notes = [base + k for k in (0, 4, 7, 12, 16, 19, 24)]
    for k in range(n):
        f = midi(notes[k % len(notes)]); at = k * (dur*.45/n)
        place(out, pan(bell(f, .6, vol*(1-k/n*.5), .6), rng.uniform(-.7, .7)), at)
    return out

# ---------- 仕上げ ----------
def reverb(x, wet=.25, length=1.6, damp=3.0):
    n = int(length*SR); t = np.arange(n)/SR
    ir = np.stack([lp(rng.normal(0, 1, n), 7000)*np.exp(-t*damp), lp(rng.normal(0, 1, n), 7000)*np.exp(-t*damp)], 1)
    ir[:int(.012*SR)] = 0; ir /= np.sqrt((ir**2).sum(0))
    tail = np.pad(x, ((0, n), (0, 0)))
    w = np.stack([fftconvolve(tail[:, c], ir[:, c])[:len(tail)] for c in (0, 1)], 1)
    return tail*(1-wet*.4) + w*wet

def master(x, peak=.72):
    x = np.tanh(x * 1.2) / np.tanh(1.2)
    x = x / (np.abs(x).max() + 1e-9) * peak
    # 末尾の無音を切り、短いフェードアウト
    thr = np.where(np.abs(x).max(1) > 1e-3)[0]; end = thr[-1] + int(.05*SR) if len(thr) else len(x)
    x = x[:end]; f = int(.04*SR); x[-f:] *= np.linspace(1, 0, f)[:, None]
    fi = int(.002*SR); x[:fi] *= np.linspace(0, 1, fi)[:, None]
    return x

def save(name, x):
    wav = os.path.join(OUT, name + '.wav'); mp3 = os.path.join(OUT, name + '.mp3')
    wavfile.write(wav, SR, (x*32767).astype(np.int16))
    subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-i', wav, '-codec:a', 'libmp3lame', '-b:a', '128k', mp3], check=True)
    os.remove(wav)
    print(f'{name:8s} {len(x)/SR:4.2f}s {os.path.getsize(mp3)//1024}KB')

def buf(dur): return np.zeros((int(dur*SR), 2))

# ---------- 各効果音 ----------
# タップ：やわらかい木琴の「コッ」
b = buf(.2); place(b, marimba(midi(84), .18, .5), 0); save('tap', master(reverb(b, .08, .4), .5))

# マスを開けた：キラッ（ベル2音＋きらめき）
b = buf(1.0)
place(b, pan(bell(midi(88), .9, .55), -.2), 0)
place(b, pan(bell(midi(95), .9, .5), .2), .07)
place(b, pluck(midi(100), .5, .12), .1)
place(b, shimmer(.7, 96, .07, 6), .12)
save('open', master(reverb(b, .3, 1.2), .66))

# マスを閉じた：下がる2音
b = buf(.45); place(b, marimba(midi(79), .3, .45), 0); place(b, marimba(midi(72), .35, .45), .09)
save('close', master(reverb(b, .12, .6), .5))

# リーチ：シュワーッ → ジャン！（金管スタブ＋キック＋小さめシンバル）
b = buf(1.6)
place(b, riser(.42, .4), 0)
for n_, p_ in ((57, -.3), (61, 0), (64, .3), (69, 0)):
    place(b, pan(brass(midi(n_), .55, .32, .015, 1.2), p_), .42)
place(b, kick(.8), .42); place(b, crash(1.0, .13), .42)
place(b, timpani(110, .6, .45), .42)
save('reach', master(reverb(b, .28, 1.4)))

# ビンゴ：ファンファーレ「タタタ・ターン！」＋ティンパニ＋シンバル＋きらめき
b = buf(3.4); beat = .12
chordG = (67, 71, 74); chordC = (72, 76, 79, 84)
for k in range(3):
    for n_ in chordG: place(b, pan(brass(midi(n_), beat*.9, .26, .01, 1.1), (n_-71)/10), k*beat)
    place(b, timpani(98, .3, .35), k*beat)
for n_ in chordC: place(b, pan(brass(midi(n_), 1.6, .28, .02, 1.3), (n_-78)/12), 3*beat)
for n_ in (48, 55): place(b, brass(midi(n_), 1.6, .22, .02, .8), 3*beat)
place(b, kick(.9), 3*beat); place(b, crash(2.0, .17), 3*beat); place(b, timpani(65, 1.2, .6), 3*beat)
place(b, shimmer(1.4, 96, .1, 12), 3*beat + .1)
save('bingo', master(reverb(b, .3, 1.8)))

# 1位（王冠）：ハープのグリッサンド → ベルの和音
b = buf(2.6)
gl = [60, 62, 64, 67, 69, 72, 74, 76, 79, 81, 84, 86, 88]
for k, n_ in enumerate(gl): place(b, pan(pluck(midi(n_), 1.0, .28), -.6 + k/len(gl)*1.2), k*.035)
at = len(gl)*.035 + .02
for n_, p_ in ((84, -.3), (88, .3), (91, 0), (96, 0)):
    place(b, pan(bell(midi(n_), 1.6, .3), p_), at)
place(b, brass(midi(60), 1.0, .18, .08, .6), at); place(b, brass(midi(67), 1.0, .14, .08, .6), at)
place(b, crash(1.4, .07), at)
save('crown', master(reverb(b, .35, 2.0)))

# パーフェクト：大ファンファーレ（C→F→G→C）
b = buf(4.6); s = .32
prog = [((60, 64, 67, 72), 0), ((65, 69, 72, 77), s), ((67, 71, 74, 79), 2*s), ((72, 76, 79, 84, 88), 3*s)]
for chord, at in prog:
    last = at == 3*s; dur = 2.2 if last else s*.92
    for n_ in chord: place(b, pan(brass(midi(n_), dur, .22, .015, 1.3 if last else 1.0), (n_-74)/16), at)
    place(b, brass(midi(chord[0]-12), dur, .2, .015, .7), at)
    place(b, timpani(midi(chord[0]-24), .5 if not last else 1.4, .5), at)
for k in range(10): place(b, timpani(98, .15, .18 + k*.02), 3*s - .3 + k*.03)
place(b, kick(1.0), 3*s); place(b, crash(2.6, .18), 3*s)
place(b, shimmer(2.0, 96, .1, 16), 3*s + .1)
save('perfect', master(reverb(b, .32, 2.2)))
