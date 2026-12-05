// Виртуальный цех (настольный прототип). Данные приходят из Python через JSON.
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/OrbitControls.js';
import { CSS2DRenderer, CSS2DObject } from 'three/addons/CSS2DRenderer.js';

const COLORS = { work: 0x43a047, wait: 0x78909c, warn: 0xff6d00 };
const ST_TEXT = { work: 'работает', wait: 'ожидание', warn: 'предупреждение' };
const MODE_TEXT = { production: 'производство', idle: 'ожидание', washing: 'мойка CIP' };

const EQUIP = [
  { id: 'tank', name: 'Резервуар сырья', line: 0, kind: 'tank' },
  { id: 'past1', name: 'Пастеризатор (линия 1)', line: 1, kind: 'pasteurizer' },
  { id: 'cool1', name: 'Охладитель (линия 1)', line: 1, kind: 'cooler' },
  { id: 'fill1', name: 'Фасовочная линия 1', line: 1, kind: 'filler' },
  { id: 'past2', name: 'Пастеризатор (линия 2)', line: 2, kind: 'pasteurizer' },
  { id: 'cool2', name: 'Охладитель (линия 2)', line: 2, kind: 'cooler' },
  { id: 'fill2', name: 'Фасовочная линия 2', line: 2, kind: 'filler' },
  { id: 'panel', name: 'Панель оператора', line: 0, kind: 'panel' },
];
const SHARE_KEY = { tank: 'tank', pasteurizer: 'pasteurizer', cooler: 'cooler', filler: 'filler' };

let S = null;               // данные из state.json
let view = 'monitor';
let step = 0;
let playing = false;
let speed = 4;
let sel = null;
let scKey = 'base';
let plan = 'original';
const objs = {};            // id -> { group, lamp, label, mats, ... }

// ---------- параметры из адресной строки (для скриншотов) ----------
const q = new URLSearchParams(location.search);

// ---------- сцена ----------
const box = document.getElementById('scene');
const renderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true });
renderer.setPixelRatio(window.devicePixelRatio);
box.appendChild(renderer.domElement);
const labelRenderer = new CSS2DRenderer();
labelRenderer.domElement.style.position = 'absolute';
labelRenderer.domElement.style.top = '0';
labelRenderer.domElement.style.pointerEvents = 'none';
box.appendChild(labelRenderer.domElement);

const scene = new THREE.Scene();
scene.background = new THREE.Color(0x2a3038);
const camera = new THREE.PerspectiveCamera(45, 1, 0.1, 200);
camera.position.set(4, 15, 20);
const controls = new OrbitControls(camera, renderer.domElement);
controls.target.set(0, 1, 0);
controls.maxPolarAngle = Math.PI / 2.1;

scene.add(new THREE.HemisphereLight(0xffffff, 0x445566, 1.6));
const sun = new THREE.DirectionalLight(0xffffff, 1.6);
sun.position.set(8, 20, 10);
scene.add(sun);

const floor = new THREE.Mesh(new THREE.PlaneGeometry(40, 26), new THREE.MeshStandardMaterial({ color: 0x8d969e }));
floor.rotation.x = -Math.PI / 2;
scene.add(floor);
const grid = new THREE.GridHelper(40, 40, 0x6b747c, 0x7d868e);
grid.position.y = 0.01;
scene.add(grid);

const steel = () => new THREE.MeshStandardMaterial({ color: 0xc9d1d8, metalness: 0.6, roughness: 0.35 });

function addLabel(group, text, y) {
  const div = document.createElement('div');
  div.className = 'label';
  div.innerHTML = `${text}<i></i>`;
  const lab = new CSS2DObject(div);
  lab.position.set(0, y, 0);
  group.add(lab);
  return div;
}

function addLamp(group, y) {
  const lamp = new THREE.Mesh(new THREE.SphereGeometry(0.22, 16, 12),
    new THREE.MeshStandardMaterial({ color: COLORS.wait, emissive: COLORS.wait, emissiveIntensity: 0.6 }));
  lamp.position.y = y;
  group.add(lamp);
  return lamp;
}

function pipe(a, b, r = 0.12) {
  const va = new THREE.Vector3(...a), vb = new THREE.Vector3(...b);
  const len = va.distanceTo(vb);
  const m = new THREE.Mesh(new THREE.CylinderGeometry(r, r, len, 10), steel());
  m.position.copy(va.clone().add(vb).multiplyScalar(0.5));
  m.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), vb.clone().sub(va).normalize());
  scene.add(m);
}

function build() {
  // резервуар сырья
  {
    const g = new THREE.Group();
    g.position.set(-10, 0, 0);
    const shell = new THREE.Mesh(new THREE.CylinderGeometry(1.7, 1.7, 4.4, 32),
      new THREE.MeshStandardMaterial({ color: 0xdfe6ec, metalness: 0.4, roughness: 0.3, transparent: true, opacity: 0.45 }));
    shell.position.y = 2.6;
    const milk = new THREE.Mesh(new THREE.CylinderGeometry(1.6, 1.6, 1, 32),
      new THREE.MeshStandardMaterial({ color: 0xfffdf5 }));
    milk.position.y = 0.4;
    const legs = new THREE.Mesh(new THREE.CylinderGeometry(1.2, 1.4, 0.4, 16), steel());
    legs.position.y = 0.2;
    g.add(shell, milk, legs);
    scene.add(g);
    objs.tank = { group: g, milk, lamp: addLamp(g, 5.3), label: addLabel(g, 'Резервуар сырья', 6.0) };
  }
  for (const line of [1, 2]) {
    const z = line === 1 ? -3.2 : 3.2;
    // пастеризатор: рама и пакет пластин
    const gp = new THREE.Group();
    gp.position.set(-4, 0, z);
    const frame = new THREE.Mesh(new THREE.BoxGeometry(2.8, 0.25, 1.3), steel());
    frame.position.y = 0.3;
    gp.add(frame);
    const plateMat = new THREE.MeshStandardMaterial({ color: 0xb0bcc6, metalness: 0.7, roughness: 0.3 });
    for (let i = 0; i < 12; i++) {
      const p = new THREE.Mesh(new THREE.BoxGeometry(0.12, 1.7, 1.1), plateMat);
      p.position.set(-1.1 + i * 0.2, 1.3, 0);
      gp.add(p);
    }
    const holder = new THREE.Mesh(new THREE.CylinderGeometry(0.35, 0.35, 1.6, 16), steel());
    holder.rotation.z = Math.PI / 2;
    holder.position.set(0, 2.4, 0);
    gp.add(holder);
    scene.add(gp);
    objs['past' + line] = { group: gp, plateMat, lamp: addLamp(gp, 3.2), label: addLabel(gp, `Пастеризатор ${line}`, 3.8) };

    // охладитель с вентилятором
    const gc = new THREE.Group();
    gc.position.set(0.5, 0, z);
    const body = new THREE.Mesh(new THREE.BoxGeometry(2, 1.8, 1.5),
      new THREE.MeshStandardMaterial({ color: 0x9fc3e0, metalness: 0.3, roughness: 0.5 }));
    body.position.y = 0.9;
    const fan = new THREE.Group();
    const blade = new THREE.Mesh(new THREE.BoxGeometry(1.1, 0.04, 0.18), new THREE.MeshStandardMaterial({ color: 0x37474f }));
    fan.add(blade, blade.clone().rotateY(Math.PI / 2));
    fan.position.y = 1.85;
    const ring = new THREE.Mesh(new THREE.TorusGeometry(0.6, 0.05, 8, 24), steel());
    ring.rotation.x = Math.PI / 2;
    ring.position.y = 1.85;
    gc.add(body, fan, ring);
    scene.add(gc);
    objs['cool' + line] = { group: gc, fan, lamp: addLamp(gc, 2.6), label: addLabel(gc, `Охладитель ${line}`, 3.2) };

    // фасовочная линия: конвейер и пакеты
    const gf = new THREE.Group();
    gf.position.set(6.5, 0, z);
    const belt = new THREE.Mesh(new THREE.BoxGeometry(6, 0.2, 0.9), new THREE.MeshStandardMaterial({ color: 0x424a52 }));
    belt.position.y = 0.9;
    const legs = new THREE.Mesh(new THREE.BoxGeometry(5.6, 0.8, 0.6), steel());
    legs.position.y = 0.4;
    const head = new THREE.Mesh(new THREE.BoxGeometry(1.2, 1.6, 1.2), new THREE.MeshStandardMaterial({ color: 0xe0e4e8 }));
    head.position.set(-2.2, 1.8, 0);
    gf.add(belt, legs, head);
    const packs = [];
    const packMat = new THREE.MeshStandardMaterial({ color: 0xf5f5f5 });
    for (let i = 0; i < 8; i++) {
      const pk = new THREE.Mesh(new THREE.BoxGeometry(0.28, 0.45, 0.28), packMat);
      pk.position.set(-2.4 + i * 0.7, 1.22, 0);
      gf.add(pk);
      packs.push(pk);
    }
    // столбик загрузки линии
    const loadBar = new THREE.Mesh(new THREE.BoxGeometry(0.35, 1, 0.35), new THREE.MeshStandardMaterial({ color: 0x29b6f6 }));
    loadBar.position.set(3.6, 0.5, 0);
    const loadFrame = new THREE.Mesh(new THREE.BoxGeometry(0.4, 3, 0.4),
      new THREE.MeshStandardMaterial({ color: 0xffffff, transparent: true, opacity: 0.15 }));
    loadFrame.position.set(3.6, 1.5, 0);
    gf.add(loadBar, loadFrame);
    scene.add(gf);
    objs['fill' + line] = { group: gf, packs, loadBar, lamp: addLamp(gf, 3.0), label: addLabel(gf, `Фасовка ${line}`, 3.6) };

    pipe([-8.3, 1.0, 0], [-6.5, 1.0, z]);
    pipe([-6.5, 1.0, z], [-5.4, 1.0, z]);
    pipe([-2.6, 1.0, z], [-0.5, 1.0, z]);
    pipe([1.5, 1.0, z], [4.0, 1.4, z]);

    const sign = document.createElement('div');
    sign.className = 'label';
    sign.textContent = `Линия ${line}`;
    const so = new CSS2DObject(sign);
    so.position.set(-7.5, 0.2, z + (line === 1 ? -1.3 : 1.3));
    scene.add(so);
  }
  // панель оператора
  {
    const g = new THREE.Group();
    g.position.set(1, 0, 8.5);
    const stand = new THREE.Mesh(new THREE.BoxGeometry(2.6, 1.1, 0.9), new THREE.MeshStandardMaterial({ color: 0x546e7a }));
    stand.position.y = 0.55;
    const screenMat = new THREE.MeshStandardMaterial({ color: 0x0d47a1, emissive: 0x0d47a1, emissiveIntensity: 0.5 });
    const screen = new THREE.Mesh(new THREE.BoxGeometry(2.4, 1.4, 0.12), screenMat);
    screen.position.set(0, 1.9, -0.1);
    screen.rotation.x = -0.25;
    g.add(stand, screen);
    scene.add(g);
    objs.panel = { group: g, screenMat, lamp: addLamp(g, 3.0), label: addLabel(g, 'Панель оператора', 3.6) };
  }
  for (const e of EQUIP) {
    objs[e.id].group.traverse(o => { o.userData.equip = e.id; });
  }
}

// ---------- вспомогательные ----------
const fmt = (x, d = 1) => (x === null || x === undefined || Number.isNaN(x)) ? '-' : Number(x).toLocaleString('ru-RU', { minimumFractionDigits: d, maximumFractionDigits: d });
const sum = (a, n) => { let s = 0; for (let i = 0; i <= n && i < a.length; i++) s += a[i] || 0; return s; };
const stepTime = i => `${String(Math.floor(i / 12)).padStart(2, '0')}:${String((i % 12) * 5).padStart(2, '0')}`;
function tariffName(i) {
  const h = Math.floor(i / 12);
  if (h >= 7 && h < 18) return 'дневной тариф';
  if (h >= 18 && h < 23) return 'пиковый тариф';
  return 'ночной тариф';
}
function curPlan() { return S.schedules[scKey][plan]; }

// статус оборудования на шаге i
function status(id, i) {
  const e = EQUIP.find(x => x.id === id);
  if (view === 'monitor') {
    const m = S.monitor;
    const mode = m.mode[i];
    const alert = m.alert[i];
    if (id === 'panel') return { st: alert ? 'warn' : 'work', mode: 'контроль линии 1' };
    if (e.line === 2) return { st: 'wait', mode: 'не задействована' };
    if (id === 'tank') return { st: mode === 'production' ? 'work' : 'wait', mode: mode === 'production' ? 'подача сырья' : 'хранение' };
    if (alert && (e.kind === 'pasteurizer' || e.kind === 'cooler')) return { st: 'warn', mode: MODE_TEXT[mode] };
    return { st: mode === 'idle' ? 'wait' : 'work', mode: MODE_TEXT[mode] };
  }
  const p = curPlan();
  if (!p) return { st: 'wait', mode: 'нет допустимого варианта' };
  if (id === 'panel') return { st: 'work', mode: 'расписание' };
  if (id === 'tank') {
    const any = p.lines.some(l => l.mode[i] === 'production');
    return { st: any ? 'work' : 'wait', mode: any ? 'подача сырья' : 'хранение' };
  }
  const l = p.lines[e.line - 1];
  const mode = l.mode[i];
  const wins = S.schedules[scKey].windows[e.line];
  const h = i / 12;
  if (!wins.some(([a, b]) => h >= a && h < b) && h >= 6) return { st: 'wait', mode: 'недоступна (ремонт)' };
  const off = l.e.every(v => v === 0);
  if (off) return { st: 'wait', mode: 'линия не используется' };
  return { st: mode === 'idle' ? 'wait' : 'work', mode: MODE_TEXT[mode] };
}

// данные линии на шаге i: {flow, load, temp, pressure, e, w, e_next, w_next, out}
function lineData(line, i) {
  if (view === 'monitor') {
    const m = S.monitor;
    if (line !== 1) return null;
    return { flow: m.flow[i], load: m.load[i], temp: m.temp[i], pressure: m.pressure[i], e: m.e[i], w: m.w[i],
      e_next: m.e_next[i], w_next: m.w_next[i], out: m.out[i], inlet: m.inlet[i], ambient: m.ambient[i],
      downtime: m.downtime[i], batch: m.batch[i] };
  }
  const p = curPlan();
  if (!p) return null;
  const l = p.lines[line - 1];
  return { flow: l.flow[i], load: l.load[i], temp: l.temp[i], pressure: l.pressure[i], e: l.e[i], w: l.w[i],
    e_next: l.e_pred[i + 1], w_next: l.w_pred[i + 1], out: l.out[i] };
}

function actionText(id, i, st) {
  const e = EQUIP.find(x => x.id === id);
  if (view === 'monitor') {
    const m = S.monitor;
    if (m.alert[i] && id !== 'tank' && e.line !== 2) {
      return 'Проверить режим работы пастеризатора и холодильной машины: сверить температуру и давление с техкартой, ' +
        'осмотреть пластины на загрязнение. Технологический режим до проверки не менять.';
    }
    if (id === 'tank') return m.tank_level[i] < 10000 ? 'Запросить приёмку сырья: остаток ниже 10 000 л.' : 'Остаток сырья достаточен для текущих партий.';
    if (e.line === 2) return 'Линия 2 в мониторинге не участвует, данные есть только по линии 1.';
    if (id === 'panel') return `Рекомендуемое расписание на следующие сутки: ${S.schedules.base.recommended.desc}.`;
    const mode = m.mode[i];
    if (mode === 'production') return `Работать по сменному заданию (партия ${m.batch[i] || '-'}), режим пастеризации 76 °C не менять.`;
    if (mode === 'washing') return 'Идёт мойка CIP по регламенту, вмешательство не требуется.';
    return 'Ожидание следующей партии, установка в горячем резерве.';
  }
  const p = curPlan();
  if (!p) return 'Для сценария нет допустимого варианта.';
  if (plan === 'original') {
    const rec = S.schedules[scKey].recommended;
    return rec ? `Перейти на рекомендуемое расписание: ${rec.desc}.` : 'Допустимого варианта нет.';
  }
  if (st.st === 'wait') return 'По рекомендуемому расписанию оборудование в ожидании.';
  return 'Работать по рекомендуемому расписанию, производительность не выходит за 4000-6000 л/ч.';
}

// ---------- обновление сцены ----------
function updateScene() {
  for (const e of EQUIP) {
    const o = objs[e.id];
    const st = status(e.id, step);
    o.st = st;
    o.lamp.material.color.setHex(COLORS[st.st]);
    o.lamp.material.emissive.setHex(COLORS[st.st]);
    o.label.className = `label ${st.st}${sel === e.id ? ' sel' : ''}`;
    o.label.querySelector('i').textContent = `${ST_TEXT[st.st]} | ${st.mode}`;
    if (e.kind === 'filler') {
      const d = lineData(e.line, step);
      const load = d ? d.load : 0;
      o.loadBar.scale.y = Math.max(load, 1) / 100 * 3;
      o.loadBar.position.y = o.loadBar.scale.y / 2;
      o.speed = (d && st.mode === 'производство') ? d.flow / 6000 : 0;
    }
    if (e.kind === 'cooler') o.speed = st.st === 'wait' ? 0 : 1;
    if (e.kind === 'pasteurizer') o.plateMat.color.setHex(st.st === 'warn' ? 0xe0a27a : 0xb0bcc6);
  }
  // уровень в резервуаре
  let level = 0.5;
  if (view === 'monitor') level = S.monitor.tank_level[step] / 100000;
  else {
    const p = curPlan();
    if (p) {
      let used = 0;
      for (const l of p.lines) used += sum(l.flow, step) / 12;
      level = Math.max(0, (S.schedules[scKey].milk_l - used)) / 100000;
    }
  }
  const h = Math.max(0.05, level * 4.2);
  objs.tank.milk.scale.y = h;
  objs.tank.milk.position.y = 0.4 + h / 2;
  objs.tank.level = level * 100000;

  document.getElementById('clock').textContent = view === 'monitor' ? S.monitor.time[step] : stepTime(step);
  document.getElementById('tariff').textContent = tariffName(step);
  document.getElementById('slider').value = step;
  drawChart();
  drawKpi();
  drawPanel();
}

function row(k, v) { return `<tr><td>${k}</td><td>${v}</td></tr>`; }

function drawPanel() {
  const title = document.getElementById('panelTitle');
  const body = document.getElementById('panelBody');
  if (!sel) return;
  const e = EQUIP.find(x => x.id === sel);
  const st = objs[sel].st;
  title.textContent = e.name;
  body.className = '';
  let h = `<span class="status st-${st.st}">${ST_TEXT[st.st]}</span> &nbsp;${st.mode}`;
  const i = step;

  if (e.kind === 'panel') {
    h += panelOperator(i);
  } else {
    const line = e.line || 1;
    const d = lineData(line, i);
    h += '<h4>Текущие параметры</h4><table>';
    if (e.kind === 'tank') {
      h += row('Остаток сырья, л', fmt(objs.tank.level, 0));
      if (view === 'monitor') h += row('Температура сырья, °C', fmt(S.monitor.inlet[i]));
      if (d) h += row('Подача на линию 1, л/ч', fmt(d.flow, 0));
      if (view === 'schedule') {
        const p2 = lineData(2, i);
        if (p2) h += row('Подача на линию 2, л/ч', fmt(p2.flow, 0));
      }
    } else if (!d) {
      h += row('Данные', 'нет');
    } else if (e.kind === 'pasteurizer') {
      h += row('Температура пастеризации, °C', fmt(d.temp));
      h += row('Допуск по техкарте, °C', '74 - 78');
      h += row('Давление, бар', fmt(d.pressure, 2));
      h += row('Расход молока, л/ч', fmt(d.flow, 0));
      h += row('Загрузка, %', fmt(d.load));
    } else if (e.kind === 'cooler') {
      h += row('Расход продукта, л/ч', fmt(d.flow, 0));
      if (d.ambient !== undefined) h += row('Температура в цехе, °C', fmt(d.ambient));
      h += row('Температура после охлаждения, °C', 'не выше 6');
      h += row('Загрузка, %', fmt(d.load));
    } else if (e.kind === 'filler') {
      h += row('Выпуск за интервал, л', fmt(d.out, 0));
      h += row('Загрузка, %', fmt(d.load));
      if (d.downtime !== undefined) h += row('Простой за интервал, мин', fmt(d.downtime, 0));
      if (d.batch !== undefined) h += row('Партия', d.batch || '-');
    }
    h += '</table>';

    const kE = S.energy_share[SHARE_KEY[e.kind]];
    const kW = S.water_share[SHARE_KEY[e.kind]];
    let dd = d;
    if (e.kind === 'tank' && view === 'schedule') {
      const a = lineData(1, i), b = lineData(2, i);
      dd = a && b ? { e: a.e + b.e, w: a.w + b.w, e_next: (a.e_next || 0) + (b.e_next || 0), w_next: (a.w_next || 0) + (b.w_next || 0) } : a;
    }
    if (dd) {
      h += '<h4>Фактическое потребление (интервал 5 мин)</h4><table>';
      h += row('Энергия участка, кВт·ч', fmt(dd.e * kE, 3));
      h += row('Вода участка, л', fmt(dd.w * kW, 1));
      h += row('Энергия линии всего, кВт·ч', fmt(dd.e, 3));
      h += '</table>';
      h += '<h4>Прогноз на следующий интервал</h4><table>';
      h += row('Энергия участка, кВт·ч', fmt(dd.e_next * kE, 3));
      h += row('Вода участка, л', fmt(dd.w_next * kW, 1));
      h += row('Энергия линии, кВт·ч', fmt(dd.e_next, 3));
      h += row('Вода линии, л', fmt(dd.w_next, 1));
      h += '</table>';
      h += `<div class="hint">Доля участка в потреблении линии расчётная: энергия ${Math.round(kE * 100)}%, вода ${Math.round(kW * 100)}%.</div>`;
    }
  }
  h += '<h4>Отклонения</h4>';
  if (view === 'monitor' && S.monitor.alert[i] && (e.kind === 'pasteurizer' || e.kind === 'cooler' || e.kind === 'panel') && e.line !== 2) {
    h += `<div class="msg bad">${S.monitor.message}.<br>Ошибка прогноза ${fmt(S.monitor.resid[i], 2)} кВт·ч при пороге ${fmt(S.monitor.threshold, 2)} кВт·ч.</div>`;
  } else {
    h += '<div class="msg ok">Отклонений не обнаружено.</div>';
  }
  h += `<h4>Рекомендуемое действие</h4><div class="msg act">${actionText(sel, i, st)}</div>`;
  body.innerHTML = h;
}

function panelOperator(i) {
  let h = '<h4>Сводка</h4><table>';
  if (view === 'monitor') {
    const m = S.monitor;
    const E = sum(m.e, i), W = sum(m.w, i), Q = sum(m.out, i);
    const alerts = m.alert.slice(0, i + 1).filter(Boolean).length;
    h += row('Дата', m.date);
    h += row('Режим линии 1', MODE_TEXT[m.mode[i]]);
    h += row('Выпуск с начала суток, л', fmt(Q, 0));
    h += row('Энергия с начала суток, кВт·ч', fmt(E, 1));
    h += row('Вода с начала суток, л', fmt(W, 0));
    h += row('Энергия на литр, кВт·ч/л', Q > 0 ? fmt(E / Q, 4) : '-');
    h += row('Интервалов с предупреждением', alerts);
    h += row('Прогноз энергии на след. интервал', fmt(m.e_next[i], 3));
    h += '</table>';
    h += `<div class="hint">Прогноз: LSTM (окно 1 ч). Детектор: опорная модель, порог P95 ошибок валидации, 3 интервала подряд.</div>`;
  } else {
    const sc = S.schedules[scKey];
    h += row('Сценарий', sc.name);
    h += row('План выпуска, л', fmt(sc.plan_l, 0));
    h += row('Запас сырья, л', fmt(sc.milk_l, 0));
    const p = curPlan();
    if (p) {
      for (const [n, l] of p.lines.entries()) h += row(`Линия ${n + 1}`, MODE_TEXT[l.mode[i]]);
    }
    h += '</table>';
  }
  return h;
}

// ---------- нижний график ----------
function drawChart() {
  const c = document.getElementById('chart');
  c.width = c.clientWidth;
  const g = c.getContext('2d');
  const W = c.width, H = c.height;
  g.clearRect(0, 0, W, H);
  const x = i => 30 + (W - 40) * i / 287;
  // зоны тарифа
  for (const [a, b, col] of [[7, 18, 'rgba(255,235,150,0.08)'], [18, 23, 'rgba(255,90,90,0.12)']]) {
    g.fillStyle = col;
    g.fillRect(x(a * 12), 0, x(b * 12) - x(a * 12), H);
  }
  g.fillStyle = '#9aa4ae';
  g.font = '10px Arial';
  for (let hh = 0; hh <= 24; hh += 3) g.fillText(String(hh).padStart(2, '0'), x(Math.min(hh * 12, 287)) - 6, H - 2);

  if (view === 'monitor') {
    const m = S.monitor;
    const max = Math.max(...m.e.filter(v => v !== null)) * 1.1;
    const y = v => H - 14 - (H - 24) * v / max;
    m.alert.forEach((a, i) => { if (a) { g.fillStyle = 'rgba(255,109,0,0.35)'; g.fillRect(x(i), 0, Math.max(2, x(1) - x(0)), H - 12); } });
    const line = (arr, col) => {
      g.strokeStyle = col; g.lineWidth = 1.2; g.beginPath();
      arr.forEach((v, i) => { if (v === null) return; i ? g.lineTo(x(i), y(v)) : g.moveTo(x(i), y(v)); });
      g.stroke();
    };
    line(m.e, '#e4e7ea');
    line(m.e_now_pred, '#4ea3ff');
    g.fillStyle = '#e4e7ea'; g.fillText('факт, кВт·ч', 36, 12);
    g.fillStyle = '#4ea3ff'; g.fillText('прогноз LSTM', 110, 12);
    g.fillStyle = '#ff8a3d'; g.fillText('предупреждение', 190, 12);
  } else {
    const p = curPlan();
    if (p) {
      const colors = { production: '#4caf50', washing: '#2196f3' };
      p.lines.forEach((l, n) => {
        const yy = 14 + n * 34;
        g.fillStyle = '#9aa4ae';
        g.fillText(`Л${n + 1}`, 4, yy + 16);
        l.mode.forEach((md, i) => {
          if (colors[md]) { g.fillStyle = colors[md]; g.fillRect(x(i), yy, Math.max(1, x(1) - x(0)), 26); }
        });
      });
    }
  }
  g.strokeStyle = '#ff5252';
  g.lineWidth = 2;
  g.beginPath(); g.moveTo(x(step), 0); g.lineTo(x(step), H - 12); g.stroke();
}

// ---------- таблица показателей ----------
function drawKpi() {
  const t = document.getElementById('kpi');
  if (view === 'monitor') {
    const m = S.monitor;
    const pe = S.price_e;
    let cost = 0;
    for (let i = 0; i <= step; i++) cost += pe[i] * (m.e[i] || 0) + S.price_w * (m.w[i] || 0);
    t.innerHTML = `<tr><th>Линия 1, ${m.date}, с 00:00 до ${m.time[step]}</th><th>значение</th></tr>` +
      `<tr><td>Выпуск продукции, л</td><td>${fmt(sum(m.out, step), 0)}</td></tr>` +
      `<tr><td>Энергия, кВт·ч</td><td>${fmt(sum(m.e, step), 1)}</td></tr>` +
      `<tr><td>Вода, л</td><td>${fmt(sum(m.w, step), 0)}</td></tr>` +
      `<tr><td>Затраты на энергию и воду, тг</td><td>${fmt(cost, 0)}</td></tr>` +
      `<tr><td>Порог отклонения, кВт·ч</td><td>${fmt(m.threshold, 2)}</td></tr>`;
    return;
  }
  const sc = S.schedules[scKey];
  const o = sc.original ? sc.original.kpi : {}, r = sc.recommended ? sc.recommended.kpi : {};
  const keys = ['Выпуск продукции, л', 'Потребление энергии, кВт·ч (симулятор)', 'Потребление воды, л (симулятор)',
    'Энергия на литр, кВт·ч/л', 'Вода на литр, л/л', 'Затраты, тг (прогноз)', 'Затраты, тг (симулятор)',
    'Производство линии 1/2, ч', 'Выполнение ограничений'];
  const c1 = plan === 'original' ? 'cur' : '', c2 = plan === 'recommended' ? 'cur' : '';
  let h = `<tr><th>Показатель за сутки</th><th class="${c1}">Исходное</th><th class="${c2}">Рекомендуемое</th></tr>`;
  for (const k of keys) {
    const f = v => (typeof v === 'number') ? fmt(v, k.includes('на литр') ? (k.includes('Энергия') ? 4 : 3) : 0) : (v ?? '-');
    h += `<tr><td>${k}</td><td class="${c1}">${f(o[k])}</td><td class="${c2}">${f(r[k])}</td></tr>`;
  }
  t.innerHTML = h;
}

// ---------- управление ----------
function setView(v) {
  view = v;
  document.getElementById('tabMonitor').classList.toggle('active', v === 'monitor');
  document.getElementById('tabSchedule').classList.toggle('active', v === 'schedule');
  document.getElementById('schedControls').hidden = v !== 'schedule';
  updatePlanDesc();
  updateScene();
}
function setPlan(p) {
  plan = p;
  document.getElementById('planOrig').classList.toggle('active', p === 'original');
  document.getElementById('planRec').classList.toggle('active', p === 'recommended');
  updatePlanDesc();
  updateScene();
}
function updatePlanDesc() {
  const p = curPlan();
  document.getElementById('planDesc').textContent = p ? p.desc : 'допустимого варианта нет';
}

function bindUi() {
  document.getElementById('tabMonitor').onclick = () => setView('monitor');
  document.getElementById('tabSchedule').onclick = () => setView('schedule');
  document.getElementById('planOrig').onclick = () => setPlan('original');
  document.getElementById('planRec').onclick = () => setPlan('recommended');
  const scSel = document.getElementById('scenario');
  for (const [k, v] of Object.entries(S.schedules)) scSel.add(new Option(v.name, k));
  scSel.value = scKey;
  scSel.onchange = () => { scKey = scSel.value; updatePlanDesc(); updateScene(); };
  const pl = document.getElementById('play');
  pl.onclick = () => { playing = !playing; pl.innerHTML = playing ? '&#10074;&#10074;' : '&#9654;'; };
  document.getElementById('speed').onchange = e => { speed = +e.target.value; };
  document.getElementById('slider').oninput = e => { step = +e.target.value; updateScene(); };

  const ray = new THREE.Raycaster();
  const mouse = new THREE.Vector2();
  let down = null;
  renderer.domElement.addEventListener('pointerdown', e => { down = [e.clientX, e.clientY]; });
  renderer.domElement.addEventListener('pointerup', e => {
    if (!down || Math.hypot(e.clientX - down[0], e.clientY - down[1]) > 4) return;
    const r = renderer.domElement.getBoundingClientRect();
    mouse.set(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1);
    ray.setFromCamera(mouse, camera);
    const hit = ray.intersectObjects(scene.children, true).find(h => h.object.userData.equip);
    if (hit) { sel = hit.object.userData.equip; updateScene(); }
  });
}

function resize() {
  const w = box.clientWidth, h = box.clientHeight;
  renderer.setSize(w, h);
  labelRenderer.setSize(w, h);
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
  if (S) drawChart();
}
window.addEventListener('resize', resize);

// ---------- цикл анимации ----------
let last = performance.now(), acc = 0;
function animate(now) {
  const dt = (now - last) / 1000;
  last = now;
  if (playing) {
    acc += dt * speed;
    if (acc >= 1) {
      step = (step + Math.floor(acc)) % 288;
      acc %= 1;
      updateScene();
    }
  }
  for (const e of EQUIP) {
    const o = objs[e.id];
    if (e.kind === 'filler' && o.speed) {
      for (const pk of o.packs) {
        pk.position.x += dt * 1.6 * o.speed;
        if (pk.position.x > 2.9) pk.position.x -= 5.6;
      }
    }
    if (e.kind === 'cooler' && o.speed) o.fan.rotation.y += dt * 8;
    if (o.st && o.st.st === 'warn') o.lamp.material.emissiveIntensity = 0.4 + 0.6 * Math.abs(Math.sin(now / 250));
    else o.lamp.material.emissiveIntensity = 0.6;
  }
  controls.update();
  renderer.render(scene, camera);
  labelRenderer.render(scene, camera);
  requestAnimationFrame(animate);
}

// ---------- загрузка данных ----------
async function loadState() {
  // сначала REST API (vr/serve.py), если его нет, то статический JSON
  for (const url of ['api/state', 'data/state.json']) {
    try {
      const r = await fetch(url, { cache: 'no-store' });
      if (r.ok) return await r.json();
    } catch (e) { /* пробуем следующий источник */ }
  }
  throw new Error('нет данных');
}

async function main() {
  build();
  resize();
  try {
    S = await loadState();
  } catch (e) {
    document.getElementById('panelBody').textContent = 'Не удалось загрузить data/state.json. Запустите python vr/serve.py.';
    return;
  }
  document.getElementById('updated').textContent = S.generated_at;
  bindUi();
  if (q.get('sc')) { scKey = q.get('sc'); document.getElementById('scenario').value = scKey; }
  if (q.get('plan')) plan = q.get('plan');
  if (q.get('t')) {
    const [hh, mm] = q.get('t').split(':').map(Number);
    step = hh * 12 + Math.floor(mm / 5);
  }
  if (q.get('sel')) sel = q.get('sel');
  setPlan(plan);
  setView(q.get('view') === 'schedule' ? 'schedule' : 'monitor');
  requestAnimationFrame(animate);
}
main();
