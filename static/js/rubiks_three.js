/**
 * rubiks_three.js
 * Three.js-based Rubik's Cube with full move animation.
 *
 * Coordinate system  (+X = Right, +Y = Up, +Z = Front)
 * Sticker layout matches the Python CubeCapture scan order:
 *   U (y=+1), F (z=+1), R (x=+1), B (z=-1), L (x=-1), D (y=-1)
 *   Each face scanned row-major as seen by the camera.
 *
 * BoxGeometry face material indices (Three.js standard):
 *   0=+X (right)  1=-X (left)  2=+Y (top)  3=-Y (bottom)
 *   4=+Z (front)  5=-Z (back)
 */

"use strict";

// ─────────────────────────────────────────────────────────────
// Sticker → cubelet mapping
// (index within the 54-element all_labels array)
// Each entry: { pos:[x,y,z], face:materialIndex }
// ─────────────────────────────────────────────────────────────
const STICKER_MAP = [
    // ── U face (indices 0-8)  – scanned: top=B(-Z), left=L(-X)
    // Row 0 (back,  y=1, z=-1):  col left(-1)→right(+1)
    { pos:[-1, 1,-1], face:2 }, { pos:[ 0, 1,-1], face:2 }, { pos:[ 1, 1,-1], face:2 },
    // Row 1 (mid,   y=1, z=0)
    { pos:[-1, 1, 0], face:2 }, { pos:[ 0, 1, 0], face:2 }, { pos:[ 1, 1, 0], face:2 },
    // Row 2 (front, y=1, z=+1)
    { pos:[-1, 1, 1], face:2 }, { pos:[ 0, 1, 1], face:2 }, { pos:[ 1, 1, 1], face:2 },

    // ── F face (indices 9-17)  – scanned: top=U(+Y), left=L(-X)
    { pos:[-1, 1, 1], face:4 }, { pos:[ 0, 1, 1], face:4 }, { pos:[ 1, 1, 1], face:4 },
    { pos:[-1, 0, 1], face:4 }, { pos:[ 0, 0, 1], face:4 }, { pos:[ 1, 0, 1], face:4 },
    { pos:[-1,-1, 1], face:4 }, { pos:[ 0,-1, 1], face:4 }, { pos:[ 1,-1, 1], face:4 },

    // ── R face (indices 18-26) – scanned: top=U(+Y), left=F(+Z)
    { pos:[ 1, 1, 1], face:0 }, { pos:[ 1, 1, 0], face:0 }, { pos:[ 1, 1,-1], face:0 },
    { pos:[ 1, 0, 1], face:0 }, { pos:[ 1, 0, 0], face:0 }, { pos:[ 1, 0,-1], face:0 },
    { pos:[ 1,-1, 1], face:0 }, { pos:[ 1,-1, 0], face:0 }, { pos:[ 1,-1,-1], face:0 },

    // ── B face (indices 27-35) – scanned: top=U(+Y), left=R(+X) [mirrored]
    { pos:[ 1, 1,-1], face:5 }, { pos:[ 0, 1,-1], face:5 }, { pos:[-1, 1,-1], face:5 },
    { pos:[ 1, 0,-1], face:5 }, { pos:[ 0, 0,-1], face:5 }, { pos:[-1, 0,-1], face:5 },
    { pos:[ 1,-1,-1], face:5 }, { pos:[ 0,-1,-1], face:5 }, { pos:[-1,-1,-1], face:5 },

    // ── L face (indices 36-44) – scanned: top=U(+Y), left=B(-Z) [mirrored]
    { pos:[-1, 1,-1], face:1 }, { pos:[-1, 1, 0], face:1 }, { pos:[-1, 1, 1], face:1 },
    { pos:[-1, 0,-1], face:1 }, { pos:[-1, 0, 0], face:1 }, { pos:[-1, 0, 1], face:1 },
    { pos:[-1,-1,-1], face:1 }, { pos:[-1,-1, 0], face:1 }, { pos:[-1,-1, 1], face:1 },

    // ── D face (indices 45-53) – scanned: top=F(+Z), left=L(-X)
    { pos:[-1,-1, 1], face:3 }, { pos:[ 0,-1, 1], face:3 }, { pos:[ 1,-1, 1], face:3 },
    { pos:[-1,-1, 0], face:3 }, { pos:[ 0,-1, 0], face:3 }, { pos:[ 1,-1, 0], face:3 },
    { pos:[-1,-1,-1], face:3 }, { pos:[ 0,-1,-1], face:3 }, { pos:[ 1,-1,-1], face:3 },
];

// ─────────────────────────────────────────────────────────────
// Move → rotation parameters
// axis/angle definitions are moved inside a getter/lazy-init 
// to ensure THREE is defined before use.
// ─────────────────────────────────────────────────────────────
let _MOVE_PARAMS = null;
function getMoveParams() {
    if (!_MOVE_PARAMS) {
        if (typeof THREE === 'undefined') {
            throw new Error("Three.js not loaded! Ensure Three.js is included before rubiks_three.js");
        }
        _MOVE_PARAMS = {
            "U":  { axis: new THREE.Vector3(0, 1, 0),  filter: (p) => p.y > 0.5,  angle:  Math.PI / 2 },
            "D":  { axis: new THREE.Vector3(0, 1, 0),  filter: (p) => p.y < -0.5, angle: -Math.PI / 2 },
            "F":  { axis: new THREE.Vector3(0, 0, 1),  filter: (p) => p.z > 0.5,  angle:  Math.PI / 2 },
            "B":  { axis: new THREE.Vector3(0, 0, 1),  filter: (p) => p.z < -0.5, angle: -Math.PI / 2 },
            "R":  { axis: new THREE.Vector3(1, 0, 0),  filter: (p) => p.x > 0.5,  angle:  Math.PI / 2 },
            "L":  { axis: new THREE.Vector3(1, 0, 0),  filter: (p) => p.x < -0.5, angle: -Math.PI / 2 },
            "UD": { axis: new THREE.Vector3(0, 1, 0),  filter: (p) => Math.abs(p.y) < 0.5, angle:  Math.PI / 2 },
            "FB": { axis: new THREE.Vector3(0, 0, 1),  filter: (p) => Math.abs(p.z) < 0.5, angle:  Math.PI / 2 },
            "RL": { axis: new THREE.Vector3(1, 0, 0),  filter: (p) => Math.abs(p.x) < 0.5, angle:  Math.PI / 2 },
        };
    }
    return _MOVE_PARAMS;
}

// ─────────────────────────────────────────────────────────────
// Logical position update after rotations (integer grid coords)
// ─────────────────────────────────────────────────────────────
function rotateLogical(pos, move, n) {
    const params = getMoveParams()[move];
    const { axis, angle: baseAngle } = params;
    const angle = baseAngle * n;
    // Rotate around axis by angle and round to nearest integer
    const v = new THREE.Vector3(...pos);
    const q = new THREE.Quaternion().setFromAxisAngle(axis, angle);
    v.applyQuaternion(q);
    return [Math.round(v.x), Math.round(v.y), Math.round(v.z)];
}

// ─────────────────────────────────────────────────────────────
// RubiksCube class
// ─────────────────────────────────────────────────────────────
class RubiksCube {
    constructor(scene, faceColors, allLabels) {
        this.scene      = scene;
        this.faceColors = faceColors;   // { "U":[r,g,b], ... }
        this.allLabels  = allLabels;    // 54-element array of face labels

        this.cubelets   = [];           // array of { mesh, logicalPos:[x,y,z] }
        this._pending   = null;         // pending animation context

        this._buildCube();
        this._colorCube();
    }

    // ── Build 27 cubelets ──────────────────────────────────
    _buildCube() {
        const DARK = new THREE.Color(0x111111);

        for (let x = -1; x <= 1; x++) {
            for (let y = -1; y <= 1; y++) {
                for (let z = -1; z <= 1; z++) {
                    const mats = [];
                    for (let f = 0; f < 6; f++) {
                        mats.push(new THREE.MeshPhongMaterial({
                            color: DARK.clone(),
                            shininess: 60,
                        }));
                    }
                    const geo  = new THREE.BoxGeometry(0.925, 0.925, 0.925);
                    const mesh = new THREE.Mesh(geo, mats);
                    mesh.position.set(x, y, z);

                    this.scene.add(mesh);
                    this.cubelets.push({ mesh, logicalPos: [x, y, z] });
                }
            }
        }
    }

    // ── Colour stickers according to captured labels ───────
    _colorCube() {
        const posKey = ([x, y, z]) => `${x},${y},${z}`;
        const lookup  = new Map(this.cubelets.map(c => [posKey(c.logicalPos), c]));

        STICKER_MAP.forEach((entry, idx) => {
            const label   = this.allLabels[idx];
            if (!label) return;
            const rgb     = this.faceColors[label];
            if (!rgb)     return;
            const color   = new THREE.Color(`rgb(${rgb[0]},${rgb[1]},${rgb[2]})`);

            const cubelet = lookup.get(posKey(entry.pos));
            if (!cubelet) return;
            cubelet.mesh.material[entry.face].color.set(color);
            cubelet.mesh.material[entry.face].needsUpdate = true;
        });
    }

    // ── Find cubelets on a given face ──────────────────────
    _getCubeletsByFilter(filterFn) {
        return this.cubelets.filter(c => filterFn(
            { x: c.logicalPos[0], y: c.logicalPos[1], z: c.logicalPos[2] }
        ));
    }

    // ── Animate a single move ──────────────────────────────
    /**
     * @param {string} move   - "U","D","F","B","R","L","UD","FB","RL"
     * @param {number} n      - quarter-turn count (1–3)
     * @param {number} durationMs - animation duration
     * @returns {Promise}     - resolves when animation finishes
     */
    animateMove(move, n, durationMs = 600) {
        return new Promise((resolve) => {
            const params = getMoveParams()[move];
            if (!params) { resolve(); return; }

            const targets    = this._getCubeletsByFilter(params.filter);
            const totalAngle = params.angle * n;

            // Create a pivot group
            const pivot = new THREE.Group();
            this.scene.add(pivot);

            targets.forEach(c => {
                // Re-attach mesh to pivot preserving world transform
                this.scene.remove(c.mesh);
                pivot.add(c.mesh);
                c.mesh.position.set(...c.logicalPos);
            });

            const startTime = performance.now();

            this._pending = { pivot, targets, move, n, params, totalAngle, durationMs, startTime, resolve };
        });
    }

    // ── Per-frame update (called from render loop) ─────────
    update() {
        if (!this._pending) return;

        const { pivot, targets, move, n, params, totalAngle,
                durationMs, startTime, resolve } = this._pending;

        const elapsed  = performance.now() - startTime;
        const rawT     = Math.min(elapsed / durationMs, 1);
        const t        = smoothStep(rawT);                // smooth interpolation
        const angle    = totalAngle * t;

        // Apply rotation to pivot
        const q = new THREE.Quaternion().setFromAxisAngle(params.axis, angle);
        pivot.setRotationFromQuaternion(q);

        if (rawT >= 1) {
            // Snap to exact angle, detach from pivot
            const finalQ = new THREE.Quaternion().setFromAxisAngle(params.axis, totalAngle);
            pivot.setRotationFromQuaternion(finalQ);
            pivot.updateMatrixWorld(true);

            targets.forEach(c => {
                // Re-attach to scene preserving world transform
                this.scene.attach(c.mesh);

                // Update logical position
                c.logicalPos = rotateLogical(c.logicalPos, move, n);

                // SNAP to grid to prevent drift accumulation
                c.mesh.position.set(c.logicalPos[0], c.logicalPos[1], c.logicalPos[2]);
                snapRotation(c.mesh);
            });

            this.scene.remove(pivot);
            this._pending = null;
            resolve();
        }
    }
}

/**
 * Snap a mesh's rotation to the nearest 90-degree increment.
 * This prevents visual "drift" over many turns.
 */
function snapRotation(mesh) {
    const step = Math.PI / 2;
    mesh.rotation.set(
        Math.round(mesh.rotation.x / step) * step,
        Math.round(mesh.rotation.y / step) * step,
        Math.round(mesh.rotation.z / step) * step
    );
}

// ─────────────────────────────────────────────────────────────
// Smooth step interpolation (easeInOut)
// ─────────────────────────────────────────────────────────────
function smoothStep(t) {
    return t * t * (3 - 2 * t);
}
