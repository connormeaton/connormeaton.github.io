// "How to" drawings: simple black stick figures drawn as SVG, start and finish poses plus short cues.
// Angles are in degrees: 0 = right, 90 = up, -90 = down, 180 = left. Side views face right.
const HOWTO = (() => {
  const L = { torso: 30, upper: 15, fore: 14, thigh: 19, shin: 19, foot: 6, head: 6.5 };
  const FLOOR = 91.5;
  const rad = d => d * Math.PI / 180;
  const go = (p, a, l) => [p[0] + l * Math.cos(rad(a)), p[1] - l * Math.sin(rad(a))];
  const add = (p, d) => [p[0] + d[0], p[1] + d[1]];

  // Build joint positions for a pose
  function build(o) {
    const J = { hip: [0, 0] };
    const front = o.view === "front";
    J.neck = go(J.hip, o.torso, o.tl || L.torso);
    J.head = go(J.neck, o.headA ?? o.torso, L.head + 2.2);
    J.back = go(go(J.neck, o.torso + 90, 6.5), o.torso + 180, 3);   // bar on upper back
    const sh = front ? [go(J.neck, o.torso + 90, 8.5), go(J.neck, o.torso - 90, 8.5)] : [J.neck, J.neck];
    const hp = front ? [go(J.hip, 180, 4.5), go(J.hip, 0, 4.5)] : [J.hip, J.hip];
    (o.arms || []).forEach((a, i) => {
      J["sh" + i] = sh[i];
      J["el" + i] = go(sh[i], a[0], L.upper);
      J["ha" + i] = go(J["el" + i], a[1], L.fore);
    });
    (o.legs || []).forEach((l, i) => {
      J["hp" + i] = hp[i];
      J["kn" + i] = go(hp[i], l[0], L.thigh);
      J["an" + i] = go(J["kn" + i], l[1], L.shin);
      J["toe" + i] = front ? go(J["an" + i], i ? -15 : 195, 4.5) : go(J["an" + i], l[2] ?? 0, L.foot);
    });
    const [jn, at] = o.anchor || ["an0", [50, 90]];
    const d = [at[0] - J[jn][0], at[1] - J[jn][1]];
    for (const k in J) J[k] = add(J[k], d);
    return J;
  }

  let SW = 1;   // stroke scale (smaller for zoomed-in frames)
  const ln = (a, b, w = 3.4, c = "#111", dash = "") =>
    `<line x1="${a[0].toFixed(1)}" y1="${a[1].toFixed(1)}" x2="${b[0].toFixed(1)}" y2="${b[1].toFixed(1)}" stroke="${c}" stroke-width="${(w * SW).toFixed(2)}" stroke-linecap="round"${dash ? ` stroke-dasharray="${dash}"` : ""}/>`;
  const circ = (p, r, fill, stroke = "", w = 0) =>
    `<circle cx="${p[0].toFixed(1)}" cy="${p[1].toFixed(1)}" r="${r}" fill="${fill}"${stroke ? ` stroke="${stroke}" stroke-width="${w}"` : ""}/>`;

  function draw(o) {
    SW = o.sw || 1;
    const J = build(o);
    const P = x => typeof x === "string" ? J[x] : x.j ? add(J[x.j], x.d || [0, 0]) : x;
    const front = o.view === "front";
    const far = front ? "#111" : "#9a9a9a";
    let s = ln([4, FLOOR], [96, FLOOR], 1.2, "#111");
    // props drawn behind the body
    const props = o.props || [];
    const behind = [], over = [];
    props.forEach(p => (p.front ? over : behind).push(p));
    const prop = p => {
      switch (p.t) {
        case "line": return ln(P(p.a), P(p.b), p.w || 2.6, "#111", p.dash || "");
        case "arrow": { // small arrow from a to b
          const a = P(p.a), b = P(p.b), ang = Math.atan2(b[1] - a[1], b[0] - a[0]), h = 2.6;
          const l = [b[0] - h * Math.cos(ang - 0.5), b[1] - h * Math.sin(ang - 0.5)], r = [b[0] - h * Math.cos(ang + 0.5), b[1] - h * Math.sin(ang + 0.5)];
          return ln(a, b, 1.6) + ln(b, l, 1.6) + ln(b, r, 1.6);
        }
        case "band": return ln(P(p.a), P(p.b), 1.6, "#111", "2.5 2");
        case "plate": { const c = P(p.at); return circ(c, p.r || 7, "#fff", "#111", 2.4) + circ(c, 1.4, "#111"); }
        case "db": return circ(P(p.at), 3.2, "#111");
        case "kb": { const c = P(p.at); return `<path d="M${(c[0] - 2.6).toFixed(1)} ${(c[1] + 2).toFixed(1)} V${(c[1] - 0.8).toFixed(1)} H${(c[0] + 2.6).toFixed(1)} V${(c[1] + 2).toFixed(1)}" fill="none" stroke="#111" stroke-width="1.8"/>` + circ(add(c, [0, 6]), 4.6, "#111"); }
        case "bar": return circ(P(p.at), 2.4, "#111");
        case "ring": { const c = P(p.at); return ln([c[0], 0], [c[0], c[1] - 3.2], 1.4) + circ(c, 3.2, "none", "#111", 1.8); }
        case "seat": { // bench seat under a point, down to the floor
          const c = P(p.at), y = c[1] + (p.dy ?? 4.5), w = p.w || 16, x = c[0] + (p.dx || 0);
          return ln([x - w / 2, y], [x + w / 2, y], 3, "#111") + ln([x, y], [x, FLOOR], 2, "#111");
        }
        case "pad": { // bench along the body (e.g. incline or flat bench under the back)
          const a = P(p.a), b = P(p.b);
          const len = Math.hypot(b[0] - a[0], b[1] - a[1]), u = [(b[0] - a[0]) / len, (b[1] - a[1]) / len];
          let n = [-u[1], u[0]]; if (n[1] < 0) n = [-n[0], -n[1]];
          const off = p.off ?? 4.6, e0 = p.ext?.[0] ?? 2, e1 = p.ext?.[1] ?? 6;
          const A = [a[0] - u[0] * e0 + n[0] * off, a[1] - u[1] * e0 + n[1] * off];
          const B = [b[0] + u[0] * e1 + n[0] * off, b[1] + u[1] * e1 + n[1] * off];
          const m = [(A[0] + B[0]) / 2, (A[1] + B[1]) / 2];
          return ln(A, B, 3, "#111") + ln(m, [m[0], FLOOR], 2, "#111");
        }
      }
      return "";
    };
    behind.forEach(p => s += prop(p));
    // far limbs (grey) first, then torso, then near limbs
    const limb = (i, c) => {
      if (J["kn" + i]) s += ln(J["hp" + i], J["kn" + i], 3.4, c) + ln(J["kn" + i], J["an" + i], 3.4, c) + ln(J["an" + i], J["toe" + i], 3, c);
    };
    const arm = (i, c) => { if (J["el" + i]) s += ln(J["sh" + i], J["el" + i], 3.2, c) + ln(J["el" + i], J["ha" + i], 3.2, c); };
    if (!front) { limb(1, far); arm(1, far); }
    if (front) { s += ln(J.sh0 || J.neck, J.sh1 || J.neck, 3.4); s += ln(go(J.hip, 180, 4.5), go(J.hip, 0, 4.5), 3.4); }
    s += ln(J.hip, J.neck, 3.8);
    s += circ(J.head, L.head, "#111");
    limb(0, "#111");
    if (front) limb(1, "#111");
    arm(0, "#111");
    if (front) arm(1, "#111");
    over.forEach(p => s += prop(p));
    return `<svg viewBox="${o.vb || "0 -10 100 110"}" xmlns="http://www.w3.org/2000/svg">${s}</svg>`;
  }

  // ---------- poses ----------
  const stand = { torso: 90, legs: [[-90, -90]], arms: [[-90, -90]] };
  const DIPBARS = [{ t: "line", a: { j: "ha0", d: [-14, 0] }, b: { j: "ha0", d: [14, 0] }, w: 3, front: true },
    { t: "line", a: { j: "ha0", d: [-12, 0] }, b: { j: "ha0", d: [-12, 41] }, w: 2 }, { t: "line", a: { j: "ha0", d: [12, 0] }, b: { j: "ha0", d: [12, 41] }, w: 2 }];
  const backBar = [{ t: "plate", at: "back", r: 5.5 }];

  const M = {
    squat: { frames: [
        { torso: 88, legs: [[-90, -90]], arms: [[-150, 70]], props: backBar },
        { torso: 48, legs: [[-6, -114]], arms: [[-175, 40]], anchor: ["an0", [52, 90]], props: backBar }],
      cues: ["Bar across the upper back, feet about shoulder-width.", "Sit the hips back and down, knees tracking over the toes.", "Drive up through the whole foot, chest tall."] },
    atg: { frames: [
        { torso: 88, legs: [[-90, -90]], arms: [[-150, 70]], props: backBar },
        { torso: 68, legs: [[12, -122]], arms: [[-160, 55]], anchor: ["an0", [48, 90]], props: backBar }],
      cues: ["Bar on the upper back, heels down.", "Sink straight down until the hips pass well below the knees.", "Let the knees travel forward; stay upright and controlled."] },
    ohpSeated: { frames: [
        { torso: 90, legs: [[0, -90]], arms: [[-35, 95]], anchor: ["hip", [40, 59]], props: [{ t: "seat", at: "hip" }, { t: "plate", at: "ha0", front: true, r: 5 }] },
        { torso: 90, legs: [[0, -90]], arms: [[84, 92]], anchor: ["hip", [40, 59]], props: [{ t: "seat", at: "hip" }, { t: "plate", at: "ha0", front: true, r: 5 }] }],
      cues: ["Sit tall, bar at the top of the chest.", "Press straight up, moving the head back slightly to clear the bar.", "Lock out overhead, then lower under control."] },
    dbOhp: { frames: [
        { view: "front", torso: 90, legs: [[-95, -90], [-85, -90]], arms: [[180, 90], [0, 90]], props: [{ t: "db", at: "ha0", front: true }, { t: "db", at: "ha1", front: true }] },
        { view: "front", torso: 90, legs: [[-95, -90], [-85, -90]], arms: [[100, 95], [80, 85]], props: [{ t: "db", at: "ha0", front: true }, { t: "db", at: "ha1", front: true }] }],
      cues: ["Dumbbells at shoulder height, elbows under the wrists.", "Brace and press up until the arms are straight.", "Lower slowly back to the shoulders."] },
    dips: { frames: [
        { torso: 84, legs: [[-100, -150]], arms: [[-75, -100]], anchor: ["ha0", [54, 50]], props: DIPBARS },
        { torso: 70, legs: [[-105, -155]], arms: [[-168, -80]], anchor: ["ha0", [54, 50]], props: DIPBARS }],
      cues: ["Start locked out on the bars, shoulders down and back.", "Lower until the upper arms are about parallel, leaning slightly forward.", "Press back up to lockout."] },
    row1: { frames: [
        { torso: 18, legs: [[-102, -98], [-80, 180, 180]], arms: [[-88, -88], [-90, -90]], anchor: ["an0", [36, 90]], props: [{ t: "seat", at: "kn1", dy: 2.5, w: 40, dx: 10 }, { t: "db", at: "ha0", front: true }] },
        { torso: 18, legs: [[-102, -98], [-80, 180, 180]], arms: [[160, -75], [-90, -90]], anchor: ["an0", [36, 90]], props: [{ t: "seat", at: "kn1", dy: 2.5, w: 40, dx: 10 }, { t: "db", at: "ha0", front: true }] }],
      cues: ["One knee and hand on the bench, back flat.", "Pull the weight toward the hip, elbow close to the body.", "Lower until the arm is straight; keep the torso still."] },
    curlSeated: { frames: [
        { torso: 90, legs: [[0, -90]], arms: [[-78, -80]], anchor: ["hip", [42, 59]], props: [{ t: "seat", at: "hip" }, { t: "db", at: "ha0", front: true }] },
        { torso: 90, legs: [[0, -90]], arms: [[-80, 78]], anchor: ["hip", [42, 59]], props: [{ t: "seat", at: "hip" }, { t: "db", at: "ha0", front: true }] }],
      cues: ["Sit tall, arms straight at your sides.", "Curl the weights up without swinging; elbows stay pinned.", "Lower slowly to a full stretch."] },
    curlBar: { frames: [
        { view: "front", torso: 90, legs: [[-95, -90], [-85, -90]], arms: [[-95, -85], [-85, -95]], props: [{ t: "line", a: { j: "ha0", d: [-4, 0] }, b: { j: "ha1", d: [4, 0] }, w: 3, front: true }] },
        { view: "front", torso: 90, legs: [[-95, -90], [-85, -90]], arms: [[-95, 82], [-85, 98]], props: [{ t: "line", a: { j: "ha0", d: [-4, 0] }, b: { j: "ha1", d: [4, 0] }, w: 3, front: true }] }],
      cues: ["Stand tall, bar at arm's length.", "Curl the bar up, elbows pinned at your sides.", "Lower slowly; no swinging."] },
    pinwheel: { frames: [
        { view: "front", torso: 90, legs: [[-95, -90], [-85, -90]], arms: [[-95, -92], [-85, -88]], props: [{ t: "db", at: "ha0", front: true }, { t: "db", at: "ha1", front: true }] },
        { view: "front", torso: 90, legs: [[-95, -90], [-85, -90]], arms: [[-95, -92], [-100, 150]], props: [{ t: "db", at: "ha0", front: true }, { t: "db", at: "ha1", front: true }] }],
      cues: ["Hold the dumbbells with palms facing in.", "Curl one across the body toward the opposite shoulder.", "Lower under control and alternate sides."] },
    uprightRow: { frames: [
        { view: "front", torso: 90, legs: [[-95, -90], [-85, -90]], arms: [[-75, -80], [-105, -100]], props: [{ t: "line", a: { j: "ha0", d: [-3, 0] }, b: { j: "ha1", d: [3, 0] }, w: 3, front: true }] },
        { view: "front", torso: 90, legs: [[-95, -90], [-85, -90]], arms: [[195, -20], [-15, 200]], props: [{ t: "line", a: { j: "ha0", d: [-3, 0] }, b: { j: "ha1", d: [3, 0] }, w: 3, front: true }] }],
      cues: ["Hold the weight in front of the thighs.", "Lead with the elbows and pull up to about mid-chest.", "Lower slowly; stop if the shoulders pinch."] },
    calfTib: { labels: ["start", "calf raise", "tib raise"], frames: [
        { torso: 90, legs: [[-90, -90, 0]], arms: [[-88, -88]], anchor: ["an0", [48, 90]], vb: "34 62 32 34", sw: 0.5 },
        { torso: 90, legs: [[-90, -90, -58]], arms: [[-88, -88]], anchor: ["toe0", [52, 90]], vb: "34 62 32 34", sw: 0.5,
          props: [{ t: "arrow", a: { j: "an0", d: [-4, 4] }, b: { j: "an0", d: [-4, -4] } }] },
        { torso: 97, legs: [[-95, -95, 40]], arms: [[-95, -95]], anchor: ["an0", [48, 90]], vb: "34 62 32 34", sw: 0.5,
          props: [{ t: "line", a: [38, 60], b: [38, 91.5], w: 2.6 }, { t: "arrow", a: { j: "toe0", d: [3, 4] }, b: { j: "toe0", d: [3, -4] } }] }],
      cues: ["Calf raise: from flat feet, rise high onto the toes, pause, lower slowly.", "Tib raise: lean back against a wall, heels down, and lift the toes toward the shins.", "Alternate or do each for 12–15 smooth reps until you feel the burn."] },
    facePull: { frames: [
        { torso: 90, legs: [[-90, -90]], arms: [[5, 5]], props: [{ t: "band", a: [94, 24], b: "ha0" }] },
        { torso: 90, legs: [[-90, -90]], arms: [[175, 62]], props: [{ t: "band", a: [94, 24], b: "ha0" }] }],
      cues: ["Band anchored at face height, arms straight out.", "Pull toward the face, elbows high, squeezing the shoulder blades.", "Return slowly."] },
    trap3: { frames: [
        { torso: 30, legs: [[-80, -100]], arms: [[-90, -90], [-35, -35]], anchor: ["an0", [36, 90]], props: [{ t: "seat", at: "ha1", dy: 1, w: 14 }, { t: "db", at: "ha0", front: true }] },
        { torso: 30, legs: [[-80, -100]], arms: [[40, 40], [-35, -35]], anchor: ["an0", [36, 90]], props: [{ t: "seat", at: "ha1", dy: 1, w: 14 }, { t: "db", at: "ha0", front: true }] }],
      cues: ["Hinge forward, free hand braced on a bench, light dumbbell hanging.", "Raise the arm up and out at an angle (a 'Y'), thumb up.", "Lead with the shoulder blade, not the arm; lower slowly."] },
    incline: { frames: [
        { torso: 145, legs: [[-5, -90]], arms: [[-60, 85]], anchor: ["hip", [58, 64]], props: [{ t: "pad", a: "hip", b: "neck", ext: [2, 12] }, { t: "plate", at: "ha0", front: true, r: 5 }] },
        { torso: 145, legs: [[-5, -90]], arms: [[66, 66]], anchor: ["hip", [58, 64]], props: [{ t: "pad", a: "hip", b: "neck", ext: [2, 12] }, { t: "plate", at: "ha0", front: true, r: 5 }] }],
      cues: ["Lie back on an incline bench, feet planted.", "Lower the weight to the upper chest, elbows slightly tucked.", "Press back up over the shoulders."] },
    pullup: { frames: [
        { torso: 90, legs: [[-95, -120]], arms: [[90, 90]], anchor: ["ha0", [50, 4]], props: [{ t: "line", a: { j: "ha0", d: [-16, 0] }, b: { j: "ha0", d: [16, 0] }, w: 3 }] },
        { torso: 84, legs: [[-100, -125]], arms: [[-95, 80]], anchor: ["ha0", [50, 4]], props: [{ t: "line", a: { j: "ha0", d: [-16, 0] }, b: { j: "ha0", d: [16, 0] }, w: 3 }] }],
      cues: ["Hang from the bar with straight arms.", "Pull the chest toward the bar until the chin clears it.", "Lower all the way down with control."] },
    bbRow: { frames: [
        { torso: 38, legs: [[-78, -100]], arms: [[-90, -90]], anchor: ["an0", [42, 90]], props: [{ t: "plate", at: "ha0", front: true }] },
        { torso: 38, legs: [[-78, -100]], arms: [[-158, -75]], anchor: ["an0", [42, 90]], props: [{ t: "plate", at: "ha0", front: true }] }],
      cues: ["Hinge to about 45°, back flat, bar hanging.", "Row the bar to the lower ribs, elbows driving back.", "Lower until the arms are straight."] },
    lateral: { frames: [
        { view: "front", torso: 90, legs: [[-95, -90], [-85, -90]], arms: [[-100, -95], [-80, -85]], props: [{ t: "db", at: "ha0", front: true }, { t: "db", at: "ha1", front: true }] },
        { view: "front", torso: 90, legs: [[-95, -90], [-85, -90]], arms: [[178, 185], [2, -5]], props: [{ t: "db", at: "ha0", front: true }, { t: "db", at: "ha1", front: true }] }],
      cues: ["Stand tall with the weights at your sides.", "Raise the arms out to the sides to shoulder height, elbows soft.", "Lower slowly; don't shrug."] },
    rearDelt: { frames: [
        { view: "front", torso: 90, tl: 15, legs: [[-105, -80], [-75, -100]], arms: [[-95, -90], [-85, -90]], anchor: ["an0", [42, 90]], props: [{ t: "db", at: "ha0", front: true }, { t: "db", at: "ha1", front: true }] },
        { view: "front", torso: 90, tl: 15, legs: [[-105, -80], [-75, -100]], arms: [[178, 182], [2, -2]], anchor: ["an0", [42, 90]], props: [{ t: "db", at: "ha0", front: true }, { t: "db", at: "ha1", front: true }] }],
      cues: ["Hinge forward until the chest is nearly parallel to the floor.", "Raise the arms out wide, leading with the back of the shoulders.", "Pause at the squeeze, then lower slowly."] },
    skull: { frames: [
        { torso: 180, legs: [[-25, -95]], arms: [[85, 165]], anchor: ["hip", [60, 64]], props: [{ t: "pad", a: "hip", b: "neck", ext: [4, 8] }, { t: "plate", at: "ha0", front: true, r: 5 }] },
        { torso: 180, legs: [[-25, -95]], arms: [[85, 85]], anchor: ["hip", [60, 64]], props: [{ t: "pad", a: "hip", b: "neck", ext: [4, 8] }, { t: "plate", at: "ha0", front: true, r: 5 }] }],
      cues: ["Lie on a bench, arms up, upper arms still.", "Bend the elbows to lower the weight behind the head for a full stretch.", "Extend back up to lockout."] },
    ohTri: { frames: [
        { torso: 90, legs: [[0, -90]], arms: [[97, -95]], anchor: ["hip", [42, 59]], props: [{ t: "seat", at: "hip" }, { t: "db", at: "ha0", front: true }] },
        { torso: 90, legs: [[0, -90]], arms: [[95, 92]], anchor: ["hip", [42, 59]], props: [{ t: "seat", at: "hip" }, { t: "db", at: "ha0", front: true }] }],
      cues: ["Hold one dumbbell overhead with both hands.", "Lower it behind the head, elbows pointing up.", "Extend back up; keep the upper arms still."] },
    legRaise: { frames: [
        { torso: 90, legs: [[-92, -96, 0]], arms: [[90, 90]], anchor: ["ha0", [50, -5]], props: [{ t: "line", a: { j: "ha0", d: [-16, 0] }, b: { j: "ha0", d: [16, 0] }, w: 3 }] },
        { torso: 98, legs: [[2, 2, 90]], arms: [[92, 88]], anchor: ["ha0", [50, -5]], props: [{ t: "line", a: { j: "ha0", d: [-16, 0] }, b: { j: "ha0", d: [16, 0] }, w: 3 }] }],
      cues: ["Hang from the bar with straight arms, shoulders engaged.", "Raise the straight legs to hip height or higher without swinging.", "Lower slowly to a dead hang."] },
    crunch: { frames: [
        { torso: 180, legs: [[45, -60]], arms: [[-2, 0]], anchor: ["hip", [58, 87]] },
        { torso: 150, legs: [[45, -60]], arms: [[-20, -10]], anchor: ["hip", [58, 87]] }],
      cues: ["Lie on your back, knees bent, feet flat.", "Curl the shoulders off the floor by rounding the upper spine.", "Lower slowly; don't pull on the neck."] },
    rdlBB: { frames: [
        { ...stand, props: [{ t: "plate", at: "ha0", front: true }] },
        { torso: 18, legs: [[-80, -98]], arms: [[-90, -90]], anchor: ["an0", [52, 90]], props: [{ t: "plate", at: "ha0", front: true }] }],
      cues: ["Stand tall, bar at the hips, knees soft.", "Push the hips back, sliding the bar down the legs, back flat.", "Stop at a deep hamstring stretch, then drive the hips forward."] },
    rdlKB: { frames: [
        { ...stand, props: [{ t: "kb", at: "ha0", front: true }] },
        { torso: 18, legs: [[-80, -98]], arms: [[-90, -90]], anchor: ["an0", [52, 90]], props: [{ t: "kb", at: "ha0", front: true }] }],
      cues: ["Hold the kettlebell in front of the hips, knees soft.", "Push the hips back, back flat, lowering the bell along the legs.", "Squeeze the glutes to stand back up."] },
    backExt: { frames: [
        { torso: -50, legs: [[222, 222]], arms: [[-110, -10]], anchor: ["an0", [22, 86]], props: [{ t: "line", a: { j: "an0", d: [0, 2] }, b: { j: "hip", d: [4, 5] }, w: 2.2 }, { t: "kb", at: "ha0", front: true }] },
        { torso: 42, legs: [[222, 222]], arms: [[-100, 40]], anchor: ["an0", [22, 86]], props: [{ t: "line", a: { j: "an0", d: [0, 2] }, b: { j: "hip", d: [4, 5] }, w: 2.2 }, { t: "kb", at: "ha0", front: true }] }],
      cues: ["Hips on the pad, weight held at the chest.", "Hinge down with a flat back.", "Raise until the body is in a straight line; don't over-arch."] },
    ql: { frames: [
        { torso: -25, legs: [[222, 222], [226, 222]], arms: [[-85, 15]], anchor: ["an0", [22, 86]], props: [{ t: "line", a: { j: "an0", d: [0, 2] }, b: { j: "hip", d: [4, 5] }, w: 2.2 }] },
        { torso: 42, legs: [[222, 222], [226, 222]], arms: [[-15, 85]], anchor: ["an0", [22, 86]], props: [{ t: "line", a: { j: "an0", d: [0, 2] }, b: { j: "hip", d: [4, 5] }, w: 2.2 }] }],
      cues: ["Lie sideways on the back-extension bench, hip on the pad, feet stacked.", "Lower the torso sideways toward the floor.", "Raise back up using the side of the waist until the body is in a straight line."] },
    thrust: { frames: [
        { torso: 140, legs: [[35, -92]], arms: [[-15, 40]], anchor: ["an0", [74, 90]], props: [{ t: "seat", at: "neck", dy: 3, w: 16, dx: -2 }, { t: "plate", at: "hip", front: true }] },
        { torso: 176, legs: [[2, -88]], arms: [[-15, 20]], anchor: ["an0", [74, 90]], props: [{ t: "seat", at: "neck", dy: 3, w: 16, dx: -2 }, { t: "plate", at: "hip", front: true }] }],
      cues: ["Upper back on the bench, bar over the hips, feet flat.", "Drive through the heels to lift the hips until the body is flat.", "Squeeze the glutes at the top, then lower."] },
    ringPush: { frames: [
        { torso: 12, legs: [[192, 192, -90]], arms: [[-90, -90]], anchor: ["ha0", [74, 72]], props: [{ t: "ring", at: "ha0" }] },
        { torso: 8, legs: [[189, 189, -90]], arms: [[-150, -60]], anchor: ["ha0", [74, 72]], props: [{ t: "ring", at: "ha0" }] }],
      cues: ["Hold the rings in a straight-body plank.", "Lower the chest between the rings, elbows close.", "Press back up, keeping the rings steady."] },
    ringRow: { frames: [
        { torso: 35, legs: [[215, 215, 90]], arms: [[78, 78]], anchor: ["an0", [16, 89]], props: [{ t: "ring", at: "ha0" }] },
        { torso: 45, legs: [[225, 225, 90]], arms: [[-150, 70]], anchor: ["an0", [16, 89]], props: [{ t: "ring", at: "ha0" }] }],
      cues: ["Lean back holding the rings, body straight, heels down.", "Pull the chest up to the rings, squeezing the shoulder blades.", "Lower slowly to straight arms."] },
    bulgarian: { frames: [
        { torso: 90, legs: [[-80, -95], [-115, 200, 180]], arms: [[-90, -90]], anchor: ["an0", [58, 90]], props: [{ t: "seat", at: "toe1", dy: 2, w: 18 }, { t: "db", at: "ha0", front: true }] },
        { torso: 82, legs: [[-8, -108], [-95, 139, 180]], arms: [[-90, -90]], anchor: ["an0", [58, 90]], props: [{ t: "seat", at: "toe1", dy: 2, w: 18 }, { t: "db", at: "ha0", front: true }] }],
      cues: ["Rear foot on the bench, front foot well forward.", "Lower straight down until the front thigh is about parallel.", "Drive up through the front heel."] },
    slRdl: { frames: [
        { torso: 90, legs: [[-90, -90], [-100, -100]], arms: [[-90, -90]], anchor: ["an0", [50, 90]], props: [{ t: "kb", at: "ha0", front: true }] },
        { torso: 8, legs: [[-85, -95], [188, 188, -90]], arms: [[-90, -90]], anchor: ["an0", [50, 90]], props: [{ t: "kb", at: "ha0", front: true }] }],
      cues: ["Stand on one leg, kettlebell in the opposite hand.", "Hinge forward as the free leg reaches back, hips square.", "Stand back up by squeezing the standing glute."] },
    nordic: { frames: [
        { torso: 90, legs: [[-90, 180, 90]], arms: [[-75, 120]], anchor: ["kn0", [42, 88]],
          props: [{ t: "line", a: { j: "an0", d: [0, -3.5] }, b: { j: "an0", d: [0, 3.5] }, w: 4 }] },
        { torso: 30, legs: [[-150, 180, 90]], arms: [[-70, -80]], anchor: ["kn0", [42, 88]],
          props: [{ t: "line", a: { j: "an0", d: [0, -3.5] }, b: { j: "an0", d: [0, 3.5] }, w: 4 }] }],
      cues: ["Kneel on a pad with the ankles anchored under something solid.", "Keep a straight line from knees to head and lower forward as slowly as you can.", "Catch yourself with your hands, then push back up and repeat."] },
    plank: { frames: [
        { torso: 6, legs: [[186, 186, -90]], arms: [[-90, 0]], anchor: ["el0", [74, 90]] }],
      cues: ["Forearms on the floor, elbows under the shoulders.", "Body in one straight line from head to heels.", "Brace the abs and glutes; breathe and hold."] },
  };

  const NAMES = {
    "Back Squat": "squat", "Barbell Back Squat": "squat", "ATG Squat": "atg",
    "Seated Overhead Press": "ohpSeated", "DB Overhead Press": "dbOhp", "Weighted Dips": "dips",
    "Single-Arm Row": "row1", "Single-Arm DB Row": "row1", "T-Bar Row or Single-Arm Row": "row1",
    "Seated DB Curl": "curlSeated", "EZ Bar Curl": "curlBar", "Pinwheel DB Curl": "pinwheel",
    "Upright Row (DB or EZ Bar)": "uprightRow",
    "Ankle Prehab (Calves / Tibs / Flexion)": "calfTib", "Calf & Tib Burnout": "calfTib", "Ankle & Calf Burnout": "calfTib",
    "Banded Face Pulls": "facePull", "DB Trap 3 Raises": "trap3",
    "BB Incline Press": "incline", "DB Incline or Flat Press": "incline", "Incline DB Press": "incline",
    "Pull-Ups": "pullup", "Weighted Chin-Ups": "pullup", "Barbell Row": "bbRow",
    "Lateral Raise": "lateral", "Lateral Raise Variation": "lateral", "DB Lateral Raise": "lateral",
    "Rear Delt Fly": "rearDelt", "EZ Bar or Tricep Extension": "skull", "DB Overhead Tricep Extension": "ohTri",
    "Leg Raises": "legRaise", "Leg Raise": "legRaise", "Crunches": "crunch",
    "BB RDL": "rdlBB", "Kettlebell RDL": "rdlKB",
    "Weighted Back Extension": "backExt", "Back Extension": "backExt", "QL Bend": "ql",
    "Barbell Glute Thrust": "thrust", "Ring Pushups": "ringPush", "Ring Rows": "ringRow",
    "Bulgarian Split Squat": "bulgarian", "Single-Leg RDL": "slRdl", "Plank": "plank", "Nordic Curls": "nordic",
  };

  return {
    has: name => !!NAMES[name],
    get: name => { const m = M[NAMES[name]]; return m && { svgs: m.frames.map(draw), cues: m.cues, labels: m.labels }; },
    all: () => Object.keys(M).map(k => ({ key: k, svgs: M[k].frames.map(draw) })),
    names: NAMES, moves: M,
  };
})();
