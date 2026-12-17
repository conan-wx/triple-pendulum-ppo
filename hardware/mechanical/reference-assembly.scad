// Three-link laboratory inverted pendulum, concept envelope only.
// Units: mm. X travel, Y pivot axes, Z up. Interior floor is Z=0.
// The geometry is deliberately solid/block-level: NO fabrication fits or tolerances.
// Render: openscad -o /tmp/pendulum-reference.png --viewall --autocenter --imgsize 1600,1000 reference-assembly.scad
/* [Review overlay] */
show_guard = true;
show_sweep = false;
show_rails = true;
/* [Planning pose] */
cart_x = 0;
pose_from_up_deg = [4, -9, 15]; // Global absolute angles, +X from +Z, not relative
/* [Placeholder layout] */
link_c2c = [160, 130, 100];
link_radial_overhang = 20;  // whole link/joint assembly (incl. fasteners etc.), still unverified
pivot_z = 455;
soft_cart_limit = 180;
switch_cart_limit = 205;
stop_cart_limit = 230;    // cart CENTER coordinate when pad touches
stop_compression = 0;    // placeholder zero for static geometry, NOT validated
cart_pad_halfspan = 60;
guard_clear_w = 1360;
guard_clear_d = 350;
guard_clear_h = 900;

/* [R1 Mechanical layout, dimensional review only] */
rail_length = 600;
block_length = 45.4;
block_half_spacing = 35;
rail_y = [-122,-63];
rail_pitch_z = 53; // bed top, carries a 13 mm overall HIWIN assembly
cart_plate_t = 9;
belt_pitch = 3;
belt_n_teeth = 22;
belt_L = 1212;
belt_y = -158;
belt_center_z = 24;
belt_center_distance = (belt_L - belt_pitch*belt_n_teeth)/2;
belt_r = belt_pitch*belt_n_teeth/(2*PI);

$fn = 40;
R = link_c2c[0] + link_c2c[1] + link_c2c[2] + link_radial_overhang;
lim = stop_cart_limit + stop_compression;
assert(soft_cart_limit < switch_cart_limit && switch_cart_limit < stop_cart_limit);
assert(rail_length/2 > lim + block_half_spacing + block_length/2,
       "End stop would not retain the full guide block on the rail.");
assert(abs(cart_x) <= lim, "Review pose is beyond the nominal cart travel.");
assert(guard_clear_w/2 > lim + R && pivot_z > R && guard_clear_h > pivot_z + R,
       "Reference capsule overlaps a guard face; review the layout.");

echo(sweep_radius=R, x_static_gap=guard_clear_w/2-lim-R,
     floor_static_gap=pivot_z-R, ceiling_static_gap=guard_clear_h-pivot_z-R,
     cart_limit_to_hard_stop=stop_cart_limit-switch_cart_limit,
     static_rail_end_gap=rail_length/2-lim-block_half_spacing-block_length/2,
     nominal_belt_centers=belt_center_distance);

function point_next(p,n) = [p[0]+link_c2c[n]*sin(pose_from_up_deg[n]), 0,
                             p[2]+link_c2c[n]*cos(pose_from_up_deg[n])];
p0=[cart_x,0,pivot_z];
p1=point_next(p0,0);
p2=point_next(p1,1);
p3=point_next(p2,2);

module axle(p, r=10, depth=24) {
    translate(p) rotate([90,0,0]) cylinder(h=depth,r=r,center=true);
}
module limb(a,b,c) {
    color(c) hull() {
        axle(a,7,11);
        axle(b,7,11);
    }
}
module guard_volume() {
    // Panels shown as nominal display dimensions, NOT thickness specifications.
    w=guard_clear_w; d=guard_clear_d; h=guard_clear_h; t=4;
    color([0.12,0.18,0.24]) translate([-w/2-t,-d/2-t,-18])
        cube([w+2*t,d+2*t,18]);
    color([0.28,0.56,0.66,0.14]) {
        translate([-w/2-t,-d/2-t,0]) cube([t,d+2*t,h]);
        translate([ w/2,  -d/2-t,0]) cube([t,d+2*t,h]);
        translate([-w/2,  -d/2-t,0]) cube([w,t,h]);
        translate([-w/2,   d/2,  0]) cube([w,t,h]);
        translate([-w/2-t,-d/2-t,h]) cube([w+2*t,d+2*t,t]);
    }
}
module track_and_stops() {
    // Representation of catalog guides and rail bed; actual supports/anchor unset.
    color([0.16,0.22,0.28]) translate([-330,-151,rail_pitch_z-12]) cube([660,120,12]);
    for (y=rail_y) {
        color([0.57,0.65,0.71]) translate([-rail_length/2,y-6,rail_pitch_z]) cube([rail_length,12,8]);
        for (xc=[-block_half_spacing,block_half_spacing])
            color([0.34,0.45,0.55]) translate([cart_x+xc-block_length/2,y-13.5,rail_pitch_z+8])
                cube([block_length,27,5]);
    }
    // Simplified belt return and pulley volumes independent of the 4 mm motor shaft.
    color([0.52,0.31,0.21]) {
        for (s=[-1,1]) axle([s*belt_center_distance/2,belt_y,belt_center_z],12,11);
        for (s=[-1,1]) translate([-belt_center_distance/2,belt_y-3,belt_center_z+s*belt_r-1.2])
            cube([belt_center_distance,6,2.4]);
    }
    for (s=[-1,1]) {
        color([0.80,0.31,0.17]) translate([s*(stop_cart_limit+cart_pad_halfspan+7)-7,-124,63])
            cube([14,60,39]);  // Inner face at +/-290 when halfspan is 60.
        color([0.94,0.70,0.18]) translate([s*switch_cart_limit-5,-148,66])
            cube([10,13,13]);  // Sensing coordinate only; flag + bracket unspecified.
    }
}
module cart() {
    // Review lump volumes; no strength assessment or manufacturing tolerances.
    color([0.18,0.45,0.58]) translate([cart_x-60,-138.5,rail_pitch_z+13]) cube([120,92,cart_plate_t]);
    color([0.13,0.33,0.42]) translate([cart_x-35,-103,rail_pitch_z+13+cart_plate_t])
        cube([70,55,max(pivot_z-(rail_pitch_z+13+cart_plate_t)+18,1)]);
    color([0.13,0.33,0.42]) translate([cart_x-22,-55,pivot_z-16]) cube([44,43,32]);
}

if(show_guard) guard_volume();
if(show_rails) track_and_stops();
cart();
if(show_sweep) {
    color([0.24,0.70,0.70,0.14]) hull() {
        axle([-lim,0,pivot_z],R,56);
        axle([ lim,0,pivot_z],R,56);
    }
}
limb(p0,p1,[0.20,0.66,0.76]);
limb(p1,p2,[0.30,0.72,0.56]);
limb(p2,p3,[0.85,0.56,0.24]);
color([0.04,0.12,0.17]) {
    axle(p0,12); axle(p1,9); axle(p2,9); axle(p3,8,16);
}
