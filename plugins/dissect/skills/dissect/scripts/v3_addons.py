"""v3_addons.py - Dissect v3 measurement add-ons (100% standalone & cross-platform).

Runs on top of timeline.py's frame-level timeline and source video to add:
  1. Dense 24 fps intra-shot motion strips (sheets/motion-*.jpg) + optional --full-24fps sheets
  2. Per-shot production forensics & live/3D lighting (made_mix, code_recreatable)
  3. Cross-cut packaging layer (unified subtitles/titles/callouts with measured hex/pill/karaoke/entrance,
     persistent cross-cut PiP/overlays, packaging/subtitles.srt)
  4. Spectral SFX classification + SFX-to-visual-event sync (±160 ms to cuts, bursts & text enters)
  5. Layered progressive VIDEO.md index (VIDEO.md + video/timeline.md + video/shots/SNN.md)
"""
import datetime as dt
import json
import math
import os
import re
import subprocess
import wave
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

AI_META_RE = re.compile(
    r'\b(sora|runway|kling|pika|luma|hailuo|minimax|seedance|veo|wan2|pixverse|heygen|synthesia|aigc|c2pa)\b',
    re.I,
)
SW_META_RE = re.compile(
    r'\b(blender|after\s*effects|premiere|davinci|resolve|remotion|capcut|final\s*cut|screen\s*studio|loom|obs)\b',
    re.I,
)


def _r(x, n=3):
    if x is None or (isinstance(x, float) and (math.isnan(x) or math.isinf(x))):
        return None
    return round(float(x), n)


def _ts3(s):
    s = max(0.0, float(s))
    m = int(s // 60)
    sec = s - m * 60
    return f'{m}:{sec:06.3f}'


def _srt_time(s):
    s = max(0.0, float(s))
    hh = int(s // 3600)
    mm = int((s % 3600) // 60)
    ss = int(s % 60)
    ms = min(999, int(round((s - int(s)) * 1000)))
    return f'{hh:02d}:{mm:02d}:{ss:02d},{ms:03d}'


def _rgb_to_hex(rgb):
    return '#{:02X}{:02X}{:02X}'.format(
        int(np.clip(rgb[0], 0, 255)),
        int(np.clip(rgb[1], 0, 255)),
        int(np.clip(rgb[2], 0, 255)),
    )


def _estimate_cct(rgb):
    c = np.clip(np.array(rgb, dtype=np.float64) / 255.0, 0.0, 1.0)
    lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    X = 0.4124 * lin[0] + 0.3576 * lin[1] + 0.1805 * lin[2]
    Y = 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]
    Z = 0.0193 * lin[0] + 0.1192 * lin[1] + 0.9505 * lin[2]
    denom = X + Y + Z
    if denom < 1e-6:
        return 6500
    x, y = X / denom, Y / denom
    if abs(0.1858 - y) < 1e-4:
        return 6500
    n = (x - 0.3320) / (0.1858 - y)
    cct = 449.0 * (n ** 3) + 3525.0 * (n ** 2) + 6823.3 * n + 5520.33
    return int(np.clip(cct, 2200, 12000))


def probe_metadata(video_path):
    cmd = ['ffprobe', '-v', 'quiet', '-print_format', 'json', '-show_format', '-show_streams', str(video_path)]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    info = json.loads(proc.stdout or '{}')
    tags = {}
    tags.update((info.get('format') or {}).get('tags') or {})
    for st in info.get('streams') or []:
        for k, v in (st.get('tags') or {}).items():
            tags.setdefault(k, v)
    blob = ' '.join(f'{k}={v}' for k, v in tags.items())
    ai_hits = [m.group(1).lower() for m in AI_META_RE.finditer(blob)]
    sw_hits = [m.group(1).lower() for m in SW_META_RE.finditer(blob)]
    try:
        sz = os.path.getsize(video_path)
        with open(video_path, 'rb') as f:
            head = f.read(262144)
            f.seek(max(0, sz - 131072))
            tail = f.read()
        raw_txt = (head + tail).decode('latin1', errors='ignore')
        ai_hits += [m.group(1).lower() for m in AI_META_RE.finditer(raw_txt)]
        sw_hits += [m.group(1).lower() for m in SW_META_RE.finditer(raw_txt)]
    except Exception:
        pass
    return {'ai_metadata_hits': sorted(set(ai_hits)), 'software_hits': sorted(set(sw_hits))}


def decode_segment_frames(video_path, t0, t1, sample_fps, tw, th, threads=2):
    dur = max(0.05, t1 - t0)
    cmd = [
        'ffmpeg', '-v', 'error', '-threads', str(threads),
        '-ss', f'{t0:.4f}', '-t', f'{dur:.4f}',
        '-i', str(video_path), '-map', '0:v:0', '-an',
        '-vf', f'fps={sample_fps:.3f},scale={tw}:{th}:flags=area,format=rgb24',
        '-f', 'rawvideo', '-',
    ]
    proc = subprocess.run(cmd, capture_output=True, timeout=120)
    raw = proc.stdout
    n1 = tw * th * 3
    n = len(raw) // n1
    return [(t0 + i / sample_fps, np.frombuffer(raw[i * n1:(i + 1) * n1], np.uint8).reshape(th, tw, 3)) for i in range(n)]


def grab_exact_frames(video_path, frame_indices, native_fps, tw, th, threads=2):
    """Grab specific 0-based native CFR frame indices, chunked to <=20 between() clauses per ffmpeg call."""
    if not frame_indices:
        return {}
    need = sorted(set(int(max(0, f)) for f in frame_indices))
    ranges = []
    for f in need:
        if ranges and f <= ranges[-1][1] + 1:
            ranges[-1][1] = f
        else:
            ranges.append([f, f])

    n1 = tw * th * 3
    out = {}
    for ci in range(0, len(ranges), 20):
        sub = ranges[ci:ci + 20]
        expr = '+'.join(f'between(n\\,{a}\\,{b})' for a, b in sub)
        cmd = [
            'ffmpeg', '-v', 'error', '-threads', str(threads),
            '-i', str(video_path), '-map', '0:v:0', '-an',
            '-vf', f"fps={native_fps:.4f},select='{expr}',scale={tw}:{th}:flags=area,format=rgb24",
            '-fps_mode', 'passthrough', '-f', 'rawvideo', '-',
        ]
        proc = subprocess.run(cmd, capture_output=True, timeout=180)
        if proc.returncode != 0:
            continue
        raw = proc.stdout
        order = [f for a, b in sub for f in range(a, b + 1)]
        for i, f in enumerate(order):
            buf = raw[i * n1:(i + 1) * n1]
            if len(buf) == n1:
                out[f] = np.frombuffer(buf, np.uint8).reshape(th, tw, 3)
    return out


# ---------------------------------------------------------------------------
# 1. INTRA-SHOT ANIMATION BURSTS + DENSE 24 FPS MOTION STRIPS
# ---------------------------------------------------------------------------

def _infer_burst_curve(vel_slice):
    v = np.asarray(vel_slice, dtype=np.float64)
    if len(v) <= 2:
        return 'snap'
    mx = float(v.max())
    if mx < 1e-6:
        return 'hold'
    vn = v / mx
    peaks = [i for i in range(1, len(vn) - 1) if vn[i] >= 0.45 and vn[i] >= vn[i - 1] and vn[i] >= vn[i + 1]]
    if len(peaks) >= 2 and (peaks[-1] - peaks[0]) >= 2 and vn[peaks[0]] > vn[peaks[-1]]:
        return 'spring_overshoot'
    pk = int(np.argmax(vn))
    pos = pk / max(1, len(vn) - 1)
    if float(np.mean(vn)) > 0.72:
        return 'sustained'
    if pos <= 0.32:
        return 'ease_out'
    if pos >= 0.68:
        return 'ease_in'
    return 'ease_in_out'


def detect_intra_shot_bursts(video_path, tl, sheets_dir, font_fn, max_strips=10, burst_fps=24.0, frames_per_burst=24, threads=2):
    vid_info = tl.get('video') or {}
    W = int(vid_info.get('width') or 1280)
    H = int(vid_info.get('height') or 720)
    native_fps = float(vid_info.get('fps') or 30.0)
    nfr_total = int(round((vid_info.get('duration_s') or 0) * native_fps))
    shots = tl.get('shots') or []
    sample_fps = min(15.0, native_fps)

    aw = 320 if W >= H else 180
    ah = int(round(aw * H / W / 2) * 2)

    all_events = []
    for sh in shots:
        sn = int(sh['n'])
        t0, t1 = float(sh['start']), float(sh['end'])
        dur = t1 - t0
        if dur < 1.1:
            continue
        scan_t1 = min(t1, t0 + 28.0)
        frames = decode_segment_frames(video_path, t0, scan_t1, sample_fps, aw, ah, threads=threads)
        if len(frames) < 5:
            continue

        grays = [cv2.cvtColor(fr, cv2.COLOR_RGB2GRAY) for _, fr in frames]
        times = [t for t, _ in frames]
        local_energy, active_boxes, raw_energy = [], [], []

        for i in range(len(grays) - 1):
            g0, g1 = grays[i], grays[i + 1]
            raw_energy.append(float(np.mean(cv2.absdiff(g1, g0))) / 255.0)
            pts0 = cv2.goodFeaturesToTrack(g0, maxCorners=120, qualityLevel=0.02, minDistance=8)
            warped = g0
            if pts0 is not None and len(pts0) >= 8:
                pts1, st, _ = cv2.calcOpticalFlowPyrLK(g0, g1, pts0, None)
                good0 = pts0[st.ravel() == 1]
                good1 = pts1[st.ravel() == 1]
                if len(good0) >= 6:
                    M, inl = cv2.estimateAffinePartial2D(good0, good1, method=cv2.RANSAC, ransacReprojThreshold=2.0)
                    if M is not None and inl is not None and int(inl.sum()) >= 5:
                        warped = cv2.warpAffine(g0, M, (aw, ah), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            resid = cv2.absdiff(g1, warped)
            mask = cv2.morphologyEx((resid > 14).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
            act_share = float(mask.mean())
            loc_e = float(np.mean(resid[mask > 0])) / 255.0 * math.sqrt(act_share) if act_share > 0.002 else 0.0
            local_energy.append(loc_e)
            ys, xs = np.where(mask > 0)
            if len(xs) >= 15:
                x0, x1 = int(xs.min()), int(xs.max())
                y0, y1 = int(ys.min()), int(ys.max())
                active_boxes.append([_r(x0 / aw, 3), _r(y0 / ah, 3), _r((x1 - x0 + 1) / aw, 3), _r((y1 - y0 + 1) / ah, 3)])
            else:
                active_boxes.append(None)

        arr = np.array(local_energy, dtype=np.float64)
        raw_arr = np.array(raw_energy, dtype=np.float64)
        sig = np.maximum(arr, raw_arr * 0.65)
        if len(sig) < 4 or float(sig.max()) < 0.015:
            continue

        sm = np.convolve(sig, np.array([0.25, 0.5, 0.25]), mode='same')
        med = float(np.median(sm))
        mad = float(np.median(np.abs(sm - med))) + 1e-4
        thr = max(0.022, med + max(2.2 * mad, 0.018))
        above = sm >= thr
        for i in range(1, len(above) - 1):
            if not above[i] and above[i - 1] and above[i + 1]:
                above[i] = True

        bursts = []
        i = 0
        while i < len(above):
            if not above[i]:
                i += 1
                continue
            j = i
            while j < len(above) and above[j]:
                j += 1
            seg = sm[i:j]
            pk_idx = i + int(np.argmax(seg))
            pk_t = times[pk_idx]
            if (pk_t - t0) > 0.28 and (t1 - pk_t) > 0.22:
                b_cands = [active_boxes[k] for k in range(max(0, pk_idx - 2), min(len(active_boxes), pk_idx + 3)) if active_boxes[k]]
                box = None
                if b_cands:
                    bx0 = min(b[0] for b in b_cands)
                    by0 = min(b[1] for b in b_cands)
                    bx1 = max(b[0] + b[2] for b in b_cands)
                    by1 = max(b[1] + b[3] for b in b_cands)
                    box = [_r(bx0, 3), _r(by0, 3), _r(bx1 - bx0, 3), _r(by1 - by0, 3)]
                b_t0, b_t1 = times[i], times[min(len(times) - 1, j)]
                f_start, f_peak, f_end = int(round(b_t0 * native_fps)), int(round(pk_t * native_fps)), int(round(b_t1 * native_fps))
                area = (box[2] * box[3]) if box else 0.0
                if area > 0.65 and float(raw_arr[pk_idx]) > float(arr[pk_idx]) * 1.3:
                    kind = 'reframe_or_full_morph'
                elif area < 0.22:
                    kind = 'element_pop_or_type'
                else:
                    kind = 'ui_card_or_layout_shift'
                bursts.append({
                    'shot': sn, 't_start': _r(b_t0, 3), 't_peak': _r(pk_t, 3), 't_end': _r(b_t1, 3),
                    'dur_s': _r(max(0.08, b_t1 - b_t0), 3),
                    'frame_start': f_start, 'frame_peak': f_peak, 'frame_end': f_end,
                    'frames_span': max(1, f_end - f_start + 1), 'active_box': box,
                    'peak_energy': _r(float(sm[pk_idx]), 4), 'curve': _infer_burst_curve(seg),
                    'kind': kind, 'score': _r(float(sm[pk_idx]) * 10.0 + min(2.5, dur / 4.0), 3),
                })
            i = j

        if not bursts and dur >= 4.0:
            n_pts = min(4, max(1, int(dur // 3.5)))
            step = len(sm) // (n_pts + 1)
            for k in range(1, n_pts + 1):
                c = k * step
                wa, wb = max(1, c - step // 2), min(len(sm) - 1, c + step // 2)
                pk_idx = wa + int(np.argmax(sm[wa:wb]))
                pk_t = times[pk_idx]
                f_peak = int(round(pk_t * native_fps))
                bursts.append({
                    'shot': sn, 't_start': _r(max(t0, pk_t - 0.4), 3), 't_peak': _r(pk_t, 3), 't_end': _r(min(t1, pk_t + 0.5), 3),
                    'dur_s': 0.9, 'frame_start': int(round(max(t0, pk_t - 0.4) * native_fps)), 'frame_peak': f_peak,
                    'frame_end': int(round(min(t1, pk_t + 0.5) * native_fps)), 'frames_span': max(1, int(round(0.9 * native_fps))),
                    'active_box': active_boxes[pk_idx], 'peak_energy': _r(float(sm[pk_idx]), 4),
                    'curve': _infer_burst_curve(sm[max(0, pk_idx - 4):min(len(sm), pk_idx + 5)]),
                    'kind': 'continuous_motion_beat', 'score': _r(float(sm[pk_idx]) * 8.0 + min(2.0, dur / 5.0), 3),
                })

        bursts.sort(key=lambda b: -b['score'])
        picked = []
        max_per_shot = 6 if dur >= 8.0 else 4
        for b in bursts:
            if all(abs(b['t_peak'] - p['t_peak']) >= 0.85 for p in picked):
                picked.append(b)
            if len(picked) >= max_per_shot:
                break
        all_events.extend(picked)

    all_events.sort(key=lambda e: -e['score'])
    selected = sorted(all_events[:max_strips], key=lambda e: e['frame_peak'])

    sheets_dir = Path(sheets_dir)
    sheets_dir.mkdir(parents=True, exist_ok=True)
    for old in sheets_dir.glob('motion-*.jpg'):
        old.unlink()
    if not selected:
        return [], []

    eff_fps = min(float(burst_fps), native_fps)
    step_f = max(1.0, native_fps / eff_fps)
    n_tiles = int(frames_per_burst)
    for idx, e in enumerate(selected, 1):
        e['burst_id'] = f'M{idx:02d}'
        e['strip_fps'] = _r(native_fps / step_f, 1)
        f0, f1, fp = e['frame_start'], e['frame_end'], e['frame_peak']
        if (f1 - f0) <= (n_tiles - 1) * step_f:
            start_f = max(0, int(round(fp - (n_tiles * 0.35) * step_f)))
            frs = [min(max(0, nfr_total - 1), int(round(start_f + k * step_f))) for k in range(n_tiles)]
        else:
            frs = [int(round(v)) for v in np.linspace(max(0, f0 - int(step_f)), min(max(0, nfr_total - 1), f1 + int(step_f)), n_tiles)]
        e['show_frames'] = frs

    aspect = H / max(1, W)
    tw = 170 if aspect > 1.25 else 210 if aspect > 0.8 else 260
    th = int(round(tw * H / W / 2) * 2)
    need_frames = sorted({f for e in selected for f in e['show_frames']})
    frame_map = grab_exact_frames(video_path, need_frames, native_fps, tw, th, threads=threads)

    fontf = font_fn(12)
    small_font = font_fn(13)
    cols = 6
    rows_per_block = max(1, math.ceil(n_tiles / cols))
    per_page = 1 if (aspect > 0.8 or n_tiles >= 24) else 2
    gap, head = 4, 28
    bw = cols * tw + (cols + 1) * gap
    bh = head + rows_per_block * th + (rows_per_block + 1) * gap

    sheet_names = []
    for pg in range(0, len(selected), per_page):
        chunk = selected[pg:pg + per_page]
        sheet = Image.new('RGB', (bw, len(chunk) * bh), (20, 22, 26))
        draw = ImageDraw.Draw(sheet)
        for bi, e in enumerate(chunk):
            y0 = bi * bh
            box_txt = ''
            if e.get('active_box'):
                bx, by, bww, bhh = e['active_box']
                box_txt = f' · box {int(bx*100)},{int(by*100)} {int(bww*100)}x{int(bhh*100)}%'
            hdr = (
                f"{e['burst_id']} · S{e['shot']} {_ts3(e['t_start'])}–{_ts3(e['t_end'])} "
                f"({e['frames_span']}f @ {e['strip_fps']}fps) · {e['kind']} · {e['curve']}{box_txt}"
            )
            draw.text((gap + 2, y0 + 6), hdr[:130], font=small_font, fill=(134, 228, 240))
            closest_peak = min(e['show_frames'], key=lambda f: abs(f - e['frame_peak']))
            for k, f in enumerate(e['show_frames']):
                x = gap + (k % cols) * (tw + gap)
                y = y0 + head + gap + (k // cols) * (th + gap)
                im = frame_map.get(f)
                if im is not None:
                    sheet.paste(Image.fromarray(im), (x, y))
                if f == closest_peak:
                    draw.rectangle([x - 2, y - 2, x + tw + 1, y + th + 1], outline=(255, 235, 59), width=3)
                lab = f"S{e['shot']} {_ts3(f / native_fps)} f{f}"
                tb = draw.textbbox((0, 0), lab, font=fontf)
                draw.rectangle([x, y, x + tb[2] - tb[0] + 8, y + tb[3] - tb[1] + 6], fill=(0, 0, 0))
                draw.text((x + 4, y + 2 - tb[1]), lab, font=fontf, fill=(255, 235, 59))
            fname = f'motion-{pg // per_page + 1:02d}.jpg'
            e['sheet'] = {'page': pg // per_page + 1, 'block': bi + 1, 'file': f'sheets/{fname}'}
        fname = f'motion-{pg // per_page + 1:02d}.jpg'
        sheet.save(sheets_dir / fname, quality=85)
        sheet_names.append(fname)

    for e in selected:
        e.pop('show_frames', None)
    return selected, sheet_names


def render_full_24fps_sheets(video_path, tl, sheets_dir, font_fn, max_seconds=60.0, threads=2):
    vinfo = tl.get('video') or {}
    W0, H0 = int(vinfo.get('width') or 1280), int(vinfo.get('height') or 720)
    dur0 = min(float(max_seconds), float(vinfo.get('duration_s') or 30.0))
    tw24 = 240 if W0 >= H0 else 150
    th24 = int(round(tw24 * H0 / W0 / 2) * 2)
    frs24 = decode_segment_frames(video_path, 0.0, dur0, 24.0, tw24, th24, threads=threads)
    sdir = Path(sheets_dir)
    for old in sdir.glob('full24-*.jpg'):
        old.unlink()
    cols, rows, gap = 6, 6, 3
    per = cols * rows
    bw24 = cols * tw24 + (cols + 1) * gap
    bh24 = rows * th24 + (rows + 1) * gap
    fontf = font_fn(11)
    names = []
    for pg in range(0, len(frs24), per):
        chunk = frs24[pg:pg + per]
        sheet = Image.new('RGB', (bw24, bh24), (16, 18, 22))
        dr = ImageDraw.Draw(sheet)
        for k, (t_, arr) in enumerate(chunk):
            x = gap + (k % cols) * (tw24 + gap)
            y = gap + (k // cols) * (th24 + gap)
            sheet.paste(Image.fromarray(arr), (x, y))
            lab = f'{_ts3(t_)} f{pg + k}'
            tb = dr.textbbox((0, 0), lab, font=fontf)
            dr.rectangle([x, y, x + tb[2] - tb[0] + 6, y + tb[3] - tb[1] + 4], fill=(0, 0, 0))
            dr.text((x + 3, y + 1 - tb[1]), lab, font=fontf, fill=(134, 228, 240))
        fname = f'full24-{pg // per + 1:02d}.jpg'
        sheet.save(sdir / fname, quality=82)
        names.append(fname)
    return names


# ---------------------------------------------------------------------------
# 2. PER-SHOT PRODUCTION FORENSICS + LIGHTING METRICS
# ---------------------------------------------------------------------------

def analyse_production_forensics(video_path, tl, meta, threads=2):
    vid_info = tl.get('video') or {}
    W = int(vid_info.get('width') or 1280)
    H = int(vid_info.get('height') or 720)
    native_fps = float(vid_info.get('fps') or 30.0)
    shots = tl.get('shots') or []

    tw = 480 if W >= H else 270
    th = int(round(tw * H / W / 2) * 2)
    shot_frame_reqs, all_req = {}, []
    for sh in shots:
        sf, ef = int(sh['start_frame']), int(sh['end_frame'])
        span = max(1, ef - sf)
        if span <= 5:
            frs = list(range(sf, ef + 1))
        else:
            pad = max(1, span // 10)
            frs = [int(round(v)) for v in np.linspace(sf + pad, max(sf + pad, ef - pad), 5)]
        shot_frame_reqs[sh['n']] = frs
        all_req.extend(frs)

    fmap = grab_exact_frames(video_path, all_req, native_fps, tw, th, threads=threads)
    ai_meta = meta.get('ai_metadata_hits') or []
    sw_meta = meta.get('software_hits') or []

    per_shot, dur_by_medium, total_dur = {}, {}, 0.0
    for sh in shots:
        sn = sh['n']
        dur = max(0.05, float(sh['dur']))
        total_dur += dur
        imgs = [fmap[f] for f in shot_frame_reqs[sn] if f in fmap]
        if not imgs:
            per_shot[sn] = {'medium_measured': 'unknown', 'confidence': 0.0, 'signals': {}}
            continue

        flat_shares, hv_ratios, noise_mads, top3_shares = [], [], [], []
        bg_blur_ratios, key_fill_ratios, ccts, key_sides, luma_means = [], [], [], [], []
        pairwise_diffs, homo_errs = [], []

        for img in imgs:
            gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
            gf = gray.astype(np.float32)
            gx = cv2.Sobel(gf, cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(gf, cv2.CV_32F, 0, 1, ksize=3)
            gmag = np.sqrt(gx * gx + gy * gy)
            flat_shares.append(float(np.mean(gmag < 6.0)))

            strong = gmag > 35.0
            if int(strong.sum()) >= 50:
                ang = np.abs(np.degrees(np.arctan2(gy[strong], gx[strong]))) % 180.0
                hv = (ang < 6.0) | (ang > 174.0) | ((ang > 84.0) & (ang < 96.0))
                hv_ratios.append(float(np.mean(hv)))
            else:
                hv_ratios.append(0.0)

            blur3 = cv2.GaussianBlur(gf, (3, 3), 0.8)
            hf = np.abs(gf - blur3)
            mid_mask = gmag < 25.0
            noise_mads.append(float(np.median(hf[mid_mask])) if int(mid_mask.sum()) > 100 else float(np.median(hf)))

            q = (img >> 4).astype(np.uint16)
            codes = (q[:, :, 0] << 8) | (q[:, :, 1] << 4) | q[:, :, 2]
            _, cnts = np.unique(codes, return_counts=True)
            cnts.sort()
            top3_shares.append(float(cnts[-3:].sum()) / float(codes.size))

            ch0, ch1, cw0, cw1 = th // 4, (3 * th) // 4, tw // 4, (3 * tw) // 4
            lap = cv2.Laplacian(gf, cv2.CV_32F)
            c_sharp = float(np.var(lap[ch0:ch1, cw0:cw1]))
            bmask = np.ones((th, tw), dtype=bool)
            bmask[ch0:ch1, cw0:cw1] = False
            bg_blur_ratios.append(c_sharp / max(1.0, float(np.var(lap[bmask]))))

            luma_means.append(float(np.mean(gf)) / 255.0)
            p90, p10 = float(np.percentile(gf, 90)), float(np.percentile(gf, 10))
            key_fill_ratios.append((p90 + 8.0) / (p10 + 8.0))
            ccts.append(_estimate_cct(img.mean(axis=(0, 1))))
            left_l, right_l = float(np.mean(gf[:, :tw // 2])), float(np.mean(gf[:, tw // 2:]))
            key_sides.append('centered_even' if abs(left_l - right_l) < 8.0 else ('left' if left_l > right_l else 'right'))

        for i in range(len(imgs) - 1):
            g0 = cv2.cvtColor(imgs[i], cv2.COLOR_RGB2GRAY)
            g1 = cv2.cvtColor(imgs[i + 1], cv2.COLOR_RGB2GRAY)
            pairwise_diffs.append(float(np.mean(cv2.absdiff(g1, g0))) / 255.0)
            pts0 = cv2.goodFeaturesToTrack(g0, maxCorners=100, qualityLevel=0.02, minDistance=8)
            if pts0 is not None and len(pts0) >= 8:
                pts1, st, _ = cv2.calcOpticalFlowPyrLK(g0, g1, pts0, None)
                good0, good1 = pts0[st.ravel() == 1], pts1[st.ravel() == 1]
                if len(good0) >= 6:
                    M, _ = cv2.estimateAffinePartial2D(good0, good1, method=cv2.RANSAC, ransacReprojThreshold=2.0)
                    if M is not None:
                        warped = cv2.warpAffine(g0, M, (tw, th), borderMode=cv2.BORDER_REPLICATE)
                        homo_errs.append(float(np.mean(cv2.absdiff(g1, warped))) / 255.0)

        flat_m, hv_m, noise_m, top3_m = float(np.mean(flat_shares)), float(np.mean(hv_ratios)), float(np.mean(noise_mads)), float(np.mean(top3_shares))
        dof_m = float(np.median(bg_blur_ratios))
        diff_m = float(np.mean(pairwise_diffs)) if pairwise_diffs else 0.0
        homo_m = float(np.mean(homo_errs)) if homo_errs else None
        cam_move = (sh.get('camera') or {}).get('move') or 'unknown'
        text_cnt = len(sh.get('text') or [])

        medium, conf, reasons = 'hybrid', 0.55, []
        if diff_m < 0.004 and (sh.get('motion_energy') or 0) < 0.03:
            medium, conf = 'held_frame', 0.88
            reasons.append(f'near-zero inter-frame diff ({diff_m:.4f})')
        elif homo_m is not None and diff_m > 0.015 and homo_m < 0.008 and flat_m < 0.55:
            medium, conf = 'still_pan_zoom', 0.80
            reasons.append(f'flat-plane homography err {homo_m:.4f} vs diff {diff_m:.4f}')
        elif flat_m >= 0.65 and (hv_m >= 0.42 or top3_m >= 0.62) and noise_m < 0.35:
            medium = 'screen_recording' if (text_cnt >= 3 and hv_m >= 0.55 and cam_move in ('static', 'push_in') and flat_m >= 0.72) else 'code_motion'
            conf = 0.78
            reasons.append(f'flat={flat_m:.2f}, hv={hv_m:.2f}, top3={top3_m:.2f}, noise={noise_m:.2f}')
        elif ai_meta:
            medium, conf = 'ai_video', 0.90
            reasons.append(f'container AIGC tag: {", ".join(ai_meta)}')
        elif noise_m >= 0.75 and flat_m < 0.45:
            medium, conf = 'live_action', 0.78
            reasons.append(f'camera noise residual ({noise_m:.2f}), natural texture (flat={flat_m:.2f})')
        elif flat_m < 0.65 and noise_m < 0.75:
            medium, conf = 'live_or_3d_check_visual', 0.45
            reasons.append(f'needs visual check (recompressed noise={noise_m:.2f}, flat={flat_m:.2f}, dof={dof_m:.2f})')
        else:
            medium, conf = ('code_motion' if hv_m > 0.40 else 'hybrid'), 0.52
            reasons.append(f'mixed signals (flat={flat_m:.2f}, hv={hv_m:.2f}, noise={noise_m:.2f})')

        if 'blender' in sw_meta and medium in ('live_or_3d_check_visual', 'hybrid'):
            medium, conf = '3d_render', max(conf, 0.85)
            reasons.append('container mentions blender')
        if 'remotion' in sw_meta and medium in ('code_motion', 'hybrid'):
            medium, conf = 'code_motion', max(conf, 0.85)
            reasons.append('container mentions remotion')

        kf, lm, cct_m = float(np.median(key_fill_ratios)), float(np.mean(luma_means)), int(np.median(ccts))
        side_m = max(set(key_sides), key=key_sides.count) if key_sides else 'centered_even'
        lstyle = 'low_key_dark' if lm < 0.25 else ('high_key_bright' if lm > 0.72 else ('high_contrast_dramatic' if kf > 6.0 else 'balanced_soft'))

        dur_by_medium[medium] = dur_by_medium.get(medium, 0.0) + dur
        per_shot[sn] = {
            'medium_measured': medium, 'confidence': _r(conf, 2), 'reasons': reasons,
            'signals': {'flat_share': _r(flat_m, 3), 'hv_edge_ratio': _r(hv_m, 3), 'noise_mad': _r(noise_m, 3),
                        'top3_color_share': _r(top3_m, 3), 'dof_ratio': _r(dof_m, 2),
                        'interframe_diff': _r(diff_m, 4), 'homography_err': _r(homo_m, 4) if homo_m is not None else None},
            'lighting': {'luma_mean': _r(lm, 3), 'key_fill_ratio': _r(kf, 2), 'cct_k': cct_m, 'key_side': side_m, 'style_hint': lstyle},
        }

    made_mix = {k: _r(v / max(0.01, total_dur), 3) for k, v in sorted(dur_by_medium.items(), key=lambda kv: -kv[1])}
    code_share = made_mix.get('code_motion', 0.0) + made_mix.get('held_frame', 0.0) + made_mix.get('still_pan_zoom', 0.0)
    non_code = sum(made_mix.get(k, 0.0) for k in ('live_action', '3d_render', 'ai_video', 'live_or_3d_check_visual'))
    code_recreatable = 'full' if (non_code <= 0.10 and code_share >= 0.75) else ('needs_external_assets' if non_code >= 0.55 else 'hybrid')
    return per_shot, {'made_mix': made_mix, 'code_recreatable': code_recreatable,
                      'ai_metadata_hits': ai_meta, 'software_hits': sw_meta}


# ---------------------------------------------------------------------------
# 3. CROSS-CUT PACKAGING, SUBTITLES & PERSISTENT OVERLAYS
# ---------------------------------------------------------------------------

def analyse_packaging(video_path, tl, out_dir, threads=2):
    vid_info = tl.get('video') or {}
    W, H = int(vid_info.get('width') or 1280), int(vid_info.get('height') or 720)
    native_fps = float(vid_info.get('fps') or 30.0)
    shots = tl.get('shots') or []

    raw_items = []
    for sh in shots:
        for tx in sh.get('text') or []:
            txt = (tx.get('text') or '').strip()
            box = tx.get('box')
            if not txt or not box or len(box) != 4:
                continue
            raw_items.append({
                'text': txt,
                'first': float(tx.get('first') if tx.get('first') is not None else sh['start']),
                'last': float(tx.get('last') if tx.get('last') is not None else sh['end']),
                'box': [float(v) for v in box],
                'cap_h_px_1080': tx.get('cap_h_px_1080'),
                'shot': int(sh['n']),
            })

    raw_items.sort(key=lambda x: (x['first'], x['box'][1]))
    tracks = []
    for it in raw_items:
        norm = re.sub(r'\s+', ' ', it['text'].lower())
        merged = False
        for tr in reversed(tracks[-8:]):
            if norm == re.sub(r'\s+', ' ', tr['text'].lower()) and (it['first'] - tr['last']) <= 0.45 and abs(it['box'][1] - tr['box'][1]) < 0.08:
                tr['last'] = max(tr['last'], it['last'])
                tr['shots'].append(it['shot'])
                merged = True
                break
        if not merged:
            tracks.append({'text': it['text'], 'first': _r(it['first'], 2), 'last': _r(it['last'], 2),
                           'box': [_r(v, 3) for v in it['box']], 'cap_h_px_1080': it['cap_h_px_1080'], 'shots': [it['shot']]})

    y_bands = {}
    for tr in tracks:
        y_bands.setdefault(round(tr['box'][1] * 10), []).append(tr)

    def is_seq_sub(yb):
        items = y_bands.get(yb) or []
        if len(items) < 3:
            return False
        overlaps = sum(1 for i in range(len(items) - 1) if items[i + 1]['first'] < items[i]['last'] - 0.15)
        return (overlaps / max(1, len(items) - 1)) < 0.35

    tw = min(640, W)
    th = int(round(tw * H / W / 2) * 2)
    req = []
    for tr in tracks[:40]:
        f_pre = max(0, int(round((tr['first'] - 0.15) * native_fps)))
        f_s = max(0, int(round((tr['first'] + 0.05) * native_fps)))
        f_m = max(0, int(round(((tr['first'] + tr['last']) / 2.0) * native_fps)))
        f_e = max(0, int(round(max(tr['first'], tr['last'] - 0.05) * native_fps)))
        tr['_frames'] = (f_pre, f_s, f_m, f_e)
        req.extend([f_pre, f_s, f_m, f_e])

    cut_pairs = []
    for sh in shots[1:]:
        if (sh.get('transition_in') or {}).get('type') == 'cut':
            cf = int(sh['start_frame'])
            fa, fb = max(0, cf - 2), cf + 2
            cut_pairs.append((sh['n'], cf, fa, fb))
            req.extend([fa, fb])

    fmap = grab_exact_frames(video_path, req, native_fps, tw, th, threads=threads)

    styled_tracks, subtitle_rows = [], []
    for tr in tracks:
        yb = round(tr['box'][1] * 10)
        cap = tr.get('cap_h_px_1080') or 0
        dur = max(0.05, tr['last'] - tr['first'])
        if is_seq_sub(yb) and tr['box'][1] >= 0.45 and cap <= 85:
            ttype = 'subtitle'
        elif cap >= 55 or (tr['box'][1] < 0.35 and len(tr['text'].split()) <= 8):
            ttype = 'headline_title'
        elif dur <= 2.5 and tr['box'][2] <= 0.45:
            ttype = 'callout'
        else:
            ttype = 'in_scene_text'

        style = {}
        frs = tr.pop('_frames', None)
        if frs:
            f_pre, f_s, f_m, f_e = frs
            im_m = fmap.get(f_m)
            if im_m is not None:
                bx, by, bww, bhh = tr['box']
                x0, y0 = int(np.clip(bx * tw, 0, tw - 4)), int(np.clip(by * th, 0, th - 4))
                x1, y1 = int(np.clip((bx + bww) * tw, x0 + 4, tw)), int(np.clip((by + bhh) * th, y0 + 4, th))
                crop = im_m[y0:y1, x0:x1]
                if crop.size >= 48:
                    border = np.concatenate([crop[0, :], crop[-1, :], crop[:, 0], crop[:, -1]], axis=0)
                    bg_rgb = np.median(border, axis=0)
                    bg_std = float(np.mean(np.std(border, axis=0)))
                    dist = np.linalg.norm(crop.astype(np.float32) - bg_rgb.astype(np.float32), axis=2)
                    fg_mask = dist > max(28.0, float(np.percentile(dist, 78)))
                    fg_rgb = np.median(crop[fg_mask], axis=0) if int(fg_mask.sum()) >= 8 else np.median(crop, axis=(0, 1))
                    style['text_hex'] = _rgb_to_hex(fg_rgb)
                    style['bg_hex'] = _rgb_to_hex(bg_rgb)
                    style['has_pill_box'] = bool(bg_std < 18.0 and float(np.mean(dist > 35.0)) > 0.08)
                    im_s, im_e = fmap.get(f_s), fmap.get(f_e)
                    if im_s is not None and im_e is not None:
                        hsv_s = cv2.cvtColor(im_s[y0:y1, x0:x1], cv2.COLOR_RGB2HSV)
                        hsv_e = cv2.cvtColor(im_e[y0:y1, x0:x1], cv2.COLOR_RGB2HSV)
                        style['karaoke_highlight'] = bool(float(np.mean(np.abs(hsv_e[:, :, 1].astype(np.float32) - hsv_s[:, :, 1].astype(np.float32)))) > 18.0)
                    im_pre = fmap.get(f_pre)
                    if im_pre is not None and im_s is not None:
                        c_pre, c_s = im_pre[y0:y1, x0:x1], im_s[y0:y1, x0:x1]
                        d_pre_s = float(np.mean(np.abs(c_s.astype(np.float32) - c_pre.astype(np.float32))))
                        d_s_m = float(np.mean(np.abs(crop.astype(np.float32) - c_s.astype(np.float32))))
                        style['entrance'] = 'direct_cut' if (d_pre_s > 25.0 and d_s_m < 8.0) else ('animated_build_or_pop' if d_s_m > 14.0 else 'fade_or_subtle')

        entry = {'type': ttype, 'text': tr['text'], 'first': tr['first'], 'last': tr['last'],
                 'box': tr['box'], 'cap_h_px_1080': tr['cap_h_px_1080'],
                 'shots': sorted(set(tr['shots'])), 'spans_cuts': len(set(tr['shots'])) > 1, 'style': style}
        styled_tracks.append(entry)
        if ttype == 'subtitle':
            subtitle_rows.append(entry)

    persistent_overlays = []
    if cut_pairs:
        gr_n, gc_n = 12, 12
        bh_g, bw_g = max(1, th // gr_n), max(1, tw // gc_n)
        static_votes = np.zeros((gr_n, gc_n), dtype=int)
        valid_cuts = 0
        for _, _, fa, fb in cut_pairs[:10]:
            ia, ib = fmap.get(fa), fmap.get(fb)
            if ia is None or ib is None:
                continue
            if float(np.mean(np.abs(ia.astype(np.float32) - ib.astype(np.float32)))) < 22.0:
                continue
            valid_cuts += 1
            for gr in range(gr_n):
                for gc in range(gc_n):
                    pa = ia[gr * bh_g:(gr + 1) * bh_g, gc * bw_g:(gc + 1) * bw_g]
                    pb = ib[gr * bh_g:(gr + 1) * bh_g, gc * bw_g:(gc + 1) * bw_g]
                    if float(np.std(pa)) > 10.0 and float(np.mean(np.abs(pa.astype(np.float32) - pb.astype(np.float32)))) < 7.5:
                        static_votes[gr, gc] += 1
        if valid_cuts >= 2:
            mask = (static_votes >= max(2, int(valid_cuts * 0.6))).astype(np.uint8)
            n_lbl, lbls, stats, _ = cv2.connectedComponentsWithStats(mask)
            for k in range(1, n_lbl):
                cx, cy, cw, ch, area = stats[k]
                if 1 <= area <= 24:
                    persistent_overlays.append({
                        'box': [_r(cx / gc_n, 3), _r(cy / gr_n, 3), _r(cw / gc_n, 3), _r(ch / gr_n, 3)],
                        'cuts_persisted': f'{int(static_votes[lbls == k].max())}/{valid_cuts}',
                        'kind': 'persistent_overlay_or_watermark',
                    })

    pkg_dir = Path(out_dir) / 'packaging'
    pkg_dir.mkdir(parents=True, exist_ok=True)
    srt_src = subtitle_rows if subtitle_rows else styled_tracks
    srt_lines = [f"{idx}\n{_srt_time(row['first'])} --> {_srt_time(row['last'])}\n{row['text']}\n" for idx, row in enumerate(srt_src, 1)]
    (pkg_dir / 'subtitles.srt').write_text('\n'.join(srt_lines), encoding='utf-8')

    type_counts = {}
    for row in styled_tracks:
        type_counts[row['type']] = type_counts.get(row['type'], 0) + 1
    return {'track_counts': type_counts, 'has_subtitles': len(subtitle_rows) > 0,
            'subtitles_srt': 'packaging/subtitles.srt', 'tracks': styled_tracks, 'persistent_overlays': persistent_overlays}


# ---------------------------------------------------------------------------
# 4. SPECTRAL SFX CLASSIFICATION + VISUAL EVENT SYNC
# ---------------------------------------------------------------------------

def analyse_sfx_sync(video_path, tl, intra_events, packaging, work_dir):
    audio = tl.get('audio') or {}
    if not audio.get('has_audio'):
        return []
    native_fps = float((tl.get('video') or {}).get('fps') or 30.0)
    shots = tl.get('shots') or []
    cues = audio.get('cues') or []

    vis_events = []
    for sh in shots[1:]:
        ti = sh.get('transition_in') or {}
        vis_events.append({
            't': float(sh['start']), 'frame': int(sh['start_frame']), 'shot': int(sh['n']),
            'event': f"cut_into_S{sh['n']}" if ti.get('type') == 'cut' else f"{ti.get('type', 'transition')}_into_S{sh['n']}",
        })
    for ev in intra_events:
        vis_events.append({'t': float(ev['t_peak']), 'frame': int(ev['frame_peak']), 'shot': int(ev['shot']),
                           'event': f"{ev['burst_id']}_{ev['kind']}"})
    for tr in (packaging.get('tracks') or []):
        vis_events.append({'t': float(tr['first']), 'frame': int(round(float(tr['first']) * native_fps)),
                           'shot': tr['shots'][0] if tr.get('shots') else 1,
                           'event': f"text_enter:{tr['type']}({tr['text'][:24]})"})

    wav_path = Path(work_dir) / 'audio_v3.wav'
    proc = subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', str(video_path), '-vn', '-ac', '1', '-ar', '22050', '-f', 'wav', str(wav_path)],
                          capture_output=True, timeout=60)
    samples, sr = None, 22050
    if proc.returncode == 0 and wav_path.exists():
        try:
            with wave.open(str(wav_path), 'rb') as wf:
                sr = wf.getframerate()
                samples = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
        except Exception:
            samples = None

    def classify_band(t):
        if samples is None or len(samples) < 2048:
            return 'accent_hit', {}
        idx = int(round(t * sr))
        win = samples[max(0, idx - int(0.08 * sr)):min(len(samples), idx + int(0.14 * sr))]
        if len(win) < 512:
            return 'accent_hit', {}
        spec = np.abs(np.fft.rfft(win * np.hanning(len(win)))) ** 2
        freqs = np.fft.rfftfreq(len(win), 1.0 / sr)
        tot = float(spec.sum()) + 1e-12
        low, mid, high = float(spec[freqs < 180].sum()) / tot, float(spec[(freqs >= 180) & (freqs < 2500)].sum()) / tot, float(spec[freqs >= 2500].sum()) / tot
        band = 'sub_boom_thump' if low >= 0.45 else ('high_whoosh_shimmer' if high >= 0.35 else ('mid_pop_click' if mid >= 0.55 else 'full_impact_hit'))
        return band, {'low': _r(low, 2), 'mid': _r(mid, 2), 'high': _r(high, 2)}

    synced = []
    for c in cues:
        ct = float(c['t'])
        sfx_band, bands = classify_band(ct)
        best_v, best_dt = None, 0.161
        for ve in vis_events:
            dt_ = ct - ve['t']
            if abs(dt_) < abs(best_dt):
                best_dt, best_v = dt_, ve
        synced.append({
            't': _r(ct, 3), 'frame': int(round(ct * native_fps)), 'shot': c.get('shot'),
            'cue_kind': c.get('kind'), 'sfx_band': sfx_band, 'bands': bands,
            'strength': c.get('strength'), 'on_beat': bool(c.get('on_beat')),
            'visual_event': best_v['event'] if best_v else None,
            'offset_ms': int(round(best_dt * 1000)) if best_v else None,
        })
    return synced


# ---------------------------------------------------------------------------
# 5. LAYERED PROGRESSIVE VIDEO.md + PLATES RENDERING
# ---------------------------------------------------------------------------

def render_videomd(tl, out_dir, plan=None):
    out_dir = Path(out_dir)
    vdir = out_dir / 'video'
    sdir = vdir / 'shots'
    sdir.mkdir(parents=True, exist_ok=True)

    vinfo = tl.get('video') or {}
    v3 = tl.get('v3') or {}
    ps = v3.get('production_summary') or {}
    pkg = v3.get('packaging') or {}
    sfx = v3.get('sfx_sync') or []
    shots = tl.get('shots') or []
    bursts = v3.get('intra_shot_events') or []

    sfx_by_shot = {}
    for c in sfx:
        sfx_by_shot.setdefault(c.get('shot'), []).append(c)

    shot_rows = []
    for sh in shots:
        sn = int(sh['n'])
        prod = sh.get('production') or {}
        med = prod.get('medium_measured') or 'unknown'
        cam = sh.get('camera') or {}
        sh_bursts = sh.get('intra_shot_bursts') or []
        sh_sfx = sfx_by_shot.get(sn) or []
        lines = [
            f"# Shot {sn:02d} ({sh['start']:.2f}–{sh['end']:.2f} s · frames {sh['start_frame']}–{sh['end_frame']} · {sh['dur']:.2f} s)",
            '',
            f"- **Medium (measured):** `{med}` (conf {prod.get('confidence', '?')})",
            f"- **Transition in:** `{(sh.get('transition_in') or {}).get('type', 'cut')}` ({(sh.get('transition_in') or {}).get('frames', 0)} f)",
            f"- **Camera:** `{cam.get('move', 'unknown')}` · ease `{cam.get('ease', '?')}` · zoom `{cam.get('zoom_per_s', '?')}/s`",
        ]
        if prod.get('lighting'):
            lt = prod['lighting']
            lines.append(f"- **Lighting (measured):** `{lt.get('style_hint')}` · luma {lt.get('luma_mean')} · key/fill {lt.get('key_fill_ratio')}:1 · {lt.get('cct_k')}K · key `{lt.get('key_side')}`")
        if sh.get('palette'):
            lines.append('- **Palette:** ' + ', '.join(f"{p['hex']} ({int(p['share']*100)}%)" for p in sh['palette'][:5]))
        if sh_bursts:
            lines.append('\n## Intra-shot animation bursts (24 fps strips)')
            for b in sh_bursts:
                lines.append(f"- **{b['burst_id']}** `{b['t_start']}–{b['t_end']}s` (f{b['frame_start']}–f{b['frame_end']}, {b['frames_span']}f) · `{b['kind']}` · curve `{b['curve']}` · strip `{(b.get('sheet') or {}).get('file', '')}`")
        if sh_sfx:
            lines.append('\n## Synced SFX cues')
            for c in sh_sfx:
                lines.append(f"- `{c['t']}s` (f{c['frame']}): `{c['sfx_band']}` -> `{c.get('visual_event') or 'independent'}` ({c.get('offset_ms')} ms)")
        (sdir / f'S{sn:02d}.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
        shot_rows.append(f"| S{sn:02d} | {sh['start']:.2f}–{sh['end']:.2f}s | {sh['dur']:.2f}s | `{med}` | `{cam.get('move', '?')}` ({cam.get('ease', '?')}) | {len(sh_bursts)} | {len(sh_sfx)} | `video/shots/S{sn:02d}.md` |")

    (vdir / 'timeline.md').write_text(
        '\n'.join(['# Timeline', '', '| Shot | Time | Dur | Medium | Camera (ease) | Bursts | SFX | Detail |',
                   '|---|---|---:|---|---|---:|---:|---|', *shot_rows, '']),
        encoding='utf-8',
    )

    made_mix = (plan or {}).get('made_mix') or ps.get('made_mix') or {}
    code_rec = (plan or {}).get('code_recreatable') or ps.get('code_recreatable') or 'unknown'
    stack_skills = (plan or {}).get('tools_and_skills') or []
    mix_str = ', '.join(f'{k}: {int(round(v * 100))}%' for k, v in made_mix.items())
    def fmt_sk(item):
        return f"`{item.get('name', '?')}` ({item.get('type', 'tool')})" if isinstance(item, dict) else f"`{item}`"
    skills_str = ', '.join(fmt_sk(t) for t in stack_skills) if stack_skills else 'confirm visually in blueprint plate 11'
    m_sheets = v3.get('motion_sheets') or []
    f24_sheets = v3.get('full24_sheets') or []

    vmd = [
        '---', 'format: video.md/v3',
        f'source: {tl.get("source", "")}',
        f'aspect: {vinfo.get("aspect", "unknown")}',
        f'resolution: {vinfo.get("width", "?")}x{vinfo.get("height", "?")}',
        f'fps: {vinfo.get("fps", "?")}',
        f'duration_s: {vinfo.get("duration_s", "?")}',
        f'shots: {len(shots)}',
        f'intra_shot_bursts: {len(bursts)}',
        f'code_recreatable: {code_rec}',
        f'made_mix: {{{mix_str}}}',
        '---', '',
        '# Video Breakdown Map (Dissect v3)', '',
        f'- **Production mix (measured):** {mix_str or "unclassified"} (`code_recreatable: {code_rec}`)',
        f'- **Tools & skills:** {skills_str}',
        f'- **Packaging:** {len(pkg.get("tracks") or [])} cross-cut text tracks (subtitles: {pkg.get("has_subtitles", False)}), {len(pkg.get("persistent_overlays") or [])} persistent overlays',
        f'- **SFX sync:** {len([c for c in sfx if c.get("visual_event")])}/{len(sfx)} cues aligned within ±160 ms of visual events', '',
        '## Read layer by layer (lowest tokens first)',
        '1. **Measured tables:** `measured.md` and `facts.md`',
        f'2. **Compact timeline (1 line/shot):** `video/timeline.md` ({len(shots)} shots)',
        f'3. **Per-shot specs:** `video/shots/S01.md` … `video/shots/S{len(shots):02d}.md`' if shots else '3. **Per-shot specs:** none',
        f'4. **24 fps intra-shot motion strips:** {", ".join(f"`sheets/{n}`" for n in m_sheets) or "none"}',
        *([f'5. **Full-film 24 fps sheets:** {len(f24_sheets)} sheets (`sheets/full24-01.jpg` … `sheets/{f24_sheets[-1]}`)'] if f24_sheets else []),
        f'- **Subtitles SRT:** `{pkg.get("subtitles_srt", "packaging/subtitles.srt")}`', '',
    ]
    (out_dir / 'VIDEO.md').write_text('\n'.join(vmd), encoding='utf-8')


def render_v3_plate_blocks(tl):
    v3 = tl.get('v3')
    if not v3:
        return []
    ps = v3.get('production_summary') or {}
    shots = tl.get('shots') or []
    bursts = v3.get('intra_shot_events') or []
    pkg = v3.get('packaging') or {}
    sfx = v3.get('sfx_sync') or []

    def blk(key, plate, body):
        return f'<!-- measured:{key} plate={plate} -->\n{body.strip()}\n<!-- /measured:{key} -->'

    mix = ps.get('made_mix') or {}
    mix_str = ' · '.join(f'`{k}` {int(round(v * 100))}%' for k, v in mix.items()) or 'unclassified'
    plines = [
        '### Production forensics by shot (measured)', '',
        f"**Measured mix:** {mix_str} · **Code-only recreatable:** `{ps.get('code_recreatable', 'unknown')}`"
        + (f" · **AI metadata tags:** `{', '.join(ps['ai_metadata_hits'])}`" if ps.get('ai_metadata_hits') else '')
        + (f" · **Software tags:** `{', '.join(ps['software_hits'])}`" if ps.get('software_hits') else ''),
        '',
        '| # | Time (s) | Measured medium | Conf | Lighting (luma · key/fill · CCT · side) | Forensic signals |',
        '|---|---|---|---:|---|---|',
    ]
    for sh in shots:
        p = sh.get('production') or {}
        lt, sig = p.get('lighting') or {}, p.get('signals') or {}
        lt_t = f"{lt.get('style_hint', '?')} ({lt.get('luma_mean', '?')} · {lt.get('key_fill_ratio', '?')}:1 · {lt.get('cct_k', '?')}K · {lt.get('key_side', '?')})" if lt else '–'
        sig_t = f"flat {sig.get('flat_share', '?')}, hv {sig.get('hv_edge_ratio', '?')}, noise {sig.get('noise_mad', '?')}, dof {sig.get('dof_ratio', '?')}" if sig else '–'
        plines.append(f"| {sh['n']} | {sh['start']:.2f}–{sh['end']:.2f} | `{p.get('medium_measured', 'unknown')}` | {p.get('confidence', '?')} | {lt_t} | {sig_t} |")

    if bursts:
        clines = [
            '### Intra-shot animation bursts & 24 fps motion strips (measured)', '',
            f"{len(bursts)} animation bursts detected inside shots (excluding hard cuts), rendered as 24 fps strips in `sheets/motion-*.jpg`.",
            '', '| Burst | Shot | Time (s) | Frames | Span | Type | Curve | Active box x·y·w·h (%) | Strip |',
            '|---|---|---|---|---:|---|---|---|---|',
        ]
        for b in bursts:
            bx = b.get('active_box')
            bx_t = f"{int(bx[0]*100)}·{int(bx[1]*100)}·{int(bx[2]*100)}·{int(bx[3]*100)}" if bx else '–'
            clines.append(f"| {b['burst_id']} | S{b['shot']} | {b['t_start']:.2f}–{b['t_end']:.2f} | f{b['frame_start']}–f{b['frame_end']} | {b['frames_span']} f | `{b['kind']}` | `{b['curve']}` | {bx_t} | `{(b.get('sheet') or {}).get('file', '–')}` |")
        b_chor = blk('choreography', 5, '\n'.join(clines))
    else:
        b_chor = blk('choreography', 5, '### Intra-shot animation bursts & 24 fps motion strips (measured)\n\nNo discrete intra-shot bursts above threshold.')

    tracks, pers = pkg.get('tracks') or [], pkg.get('persistent_overlays') or []
    klines = ['### Cross-cut text packaging & overlays (measured)', '',
              f"**Track counts:** {pkg.get('track_counts') or {}} · **Subtitles SRT:** `{pkg.get('subtitles_srt', 'packaging/subtitles.srt')}` · **Persistent cross-cut overlays/PiP:** {len(pers)}", '']
    if tracks:
        klines += ['| Type | Time (s) | Shots | Text | Text / Bg hex | Pill | Karaoke | Entrance |', '|---|---|---|---|---|---|---|---|']
        for tr in tracks[:24]:
            st = tr.get('style') or {}
            txt_c = tr['text'].replace('|', '/').replace('\n', ' ')[:44]
            klines.append(f"| `{tr['type']}` | {tr['first']:.2f}–{tr['last']:.2f} | {','.join(f'S{x}' for x in tr.get('shots') or [])} | {txt_c} | {st.get('text_hex', '?')} / {st.get('bg_hex', '?')} | {'yes' if st.get('has_pill_box') else 'no'} | {'yes' if st.get('karaoke_highlight') else 'no'} | `{st.get('entrance', '?')}` |")
    if pers:
        klines.append('\n**Persistent overlays across hard cuts:**')
        for ov in pers:
            bx = ov['box']
            klines.append(f"- Box `{int(bx[0]*100)}·{int(bx[1]*100)}·{int(bx[2]*100)}·{int(bx[3]*100)}%` ({ov['cuts_persisted']} cuts)")

    if sfx:
        aligned = [c for c in sfx if c.get('visual_event')]
        slines = ['### SFX spectral profile & visual sync (measured)', '',
                  f"{len(aligned)} of {len(sfx)} audio cues land within ±160 ms of a measured visual event.", '',
                  '| Time (s) | Frame | Shot | Spectral SFX band | Synced visual event | Offset | On beat |',
                  '|---|---:|---|---|---|---|---|']
        for c in sfx[:24]:
            off = f"{c['offset_ms']:+d} ms" if c.get('offset_ms') is not None else '–'
            slines.append(f"| {c['t']:.3f} | f{c['frame']} | S{c.get('shot', '?')} | `{c['sfx_band']}` | `{c.get('visual_event') or 'independent'}` | {off} | {'yes' if c.get('on_beat') else 'no'} |")
        b_sfx = blk('sfx_sync', 8, '\n'.join(slines))
    else:
        b_sfx = blk('sfx_sync', 8, '### SFX spectral profile & visual sync (measured)\n\nNo discrete SFX cues detected.')

    return [b_chor, blk('packaging', 6, '\n'.join(klines)), b_sfx, blk('production_mix', 11, '\n'.join(plines))]


def enrich_timeline(vid, tl, folder, work, log, font_fn, depth='standard', burst_fps=24.0, full_24fps=False, threads=2):
    """Run all v3 add-ons in-place on timeline dict T and write sheets/motion-*.jpg, packaging/subtitles.srt & VIDEO.md."""
    folder = Path(folder)
    max_strips = {'quick': 6, 'standard': 10, 'deep': 12}.get(depth, 10)
    frames_per_burst = 12 if depth == 'quick' else 24

    log('measuring v3 add-ons (24 fps intra-shot bursts, production forensics, packaging, sfx sync) ...')
    meta = probe_metadata(vid)
    bursts, motion_names = detect_intra_shot_bursts(
        vid, tl, folder / 'sheets', font_fn, max_strips=max_strips,
        burst_fps=burst_fps, frames_per_burst=frames_per_burst, threads=threads,
    )
    full24_names = render_full_24fps_sheets(vid, tl, folder / 'sheets', font_fn, threads=threads) if full_24fps else []
    prod_per_shot, prod_summary = analyse_production_forensics(vid, tl, meta, threads=threads)
    packaging = analyse_packaging(vid, tl, folder, threads=threads)
    sfx_sync = analyse_sfx_sync(vid, tl, bursts, packaging, work)

    tl['version'] = 3
    tl['measured_v3_at'] = dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds')
    tl['v3'] = {
        'production_summary': prod_summary,
        'intra_shot_events': bursts,
        'motion_sheets': motion_names,
        'full24_sheets': full24_names,
        'packaging': packaging,
        'sfx_sync': sfx_sync,
    }
    bursts_by_shot = {}
    for ev in bursts:
        bursts_by_shot.setdefault(ev['shot'], []).append(ev)
    for sh in tl.get('shots') or []:
        sh['production'] = prod_per_shot.get(sh['n'], {})
        sh['intra_shot_bursts'] = bursts_by_shot.get(sh['n'], [])

    tl.setdefault('sheets', {})['motion'] = motion_names
    if full24_names:
        tl['sheets']['full24'] = full24_names

    render_videomd(tl, folder)
    return tl
