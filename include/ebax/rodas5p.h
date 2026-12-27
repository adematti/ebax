#pragma once
// Rodas5P (Steinebach 2023, BIT 63:27), a linearly implicit method of order 5 with 8 stages, in the form that needs no product
// with the Jacobian matrix.
#include "common.h"

namespace ebax {
namespace rodas5p {

constexpr int NSTAGES = 8;
constexpr double GAMMA = 0.21193756319429014;

// Weight of stage r in the state at which stage s is evaluated, and in the state at the end of the step for s = END.
constexpr int END = NSTAGES;
HOSTDEVICE constexpr double state_weight(int s, int r) {
    constexpr double weights[9][8] = {
        {0., 0., 0., 0., 0., 0., 0., 0.},
        {3.0, 0., 0., 0., 0., 0., 0., 0.},
        {2.849394379747939, 0.45842242204463923, 0., 0., 0., 0., 0., 0.},
        {-6.954028509809101, 2.489845061869568, -10.358996098473584, 0., 0., 0., 0., 0.},
        {2.8029986275628964, 0.5072464736228206, -0.3988312541770524, -0.04721187230404641, 0., 0., 0., 0.},
        {-7.502846399306121, 2.561846144803919, -11.627539656261098, -0.18268767659942256, 0.030198172008377946, 0., 0., 0.},
        {-7.502846399306121, 2.561846144803919, -11.627539656261098, -0.18268767659942256, 0.030198172008377946, 1., 0., 0.},
        {-7.502846399306121, 2.561846144803919, -11.627539656261098, -0.18268767659942256, 0.030198172008377946, 1., 1., 0.},
        {-7.502846399306121, 2.561846144803919, -11.627539656261098, -0.18268767659942256, 0.030198172008377946, 1., 1., 1.}};
    return weights[s][r];
}

// Whether the state of stage s, or that at the end of the step, is that of stage s - 1 with only one more term. This saves operations.
HOSTDEVICE constexpr bool extends_previous(int s) {return s > 5;}
constexpr bool check_extends_previous() {
    for (int s = 1; s <= END; s++) {
        bool same = s > 1;
        for (int r = 0; r < s - 1; r++) same = same && state_weight(s, r) == state_weight(s - 1, r);
        if (same != extends_previous(s)) return false;
    }
    return true;
}
static_assert(check_extends_previous(), "extends_previous does not match the weights");

// Weight of stage r in the right-hand side of stage s, times the step.
HOSTDEVICE constexpr double stage_weight(int s, int r) {
    constexpr double weights[8][8] = {
        {0., 0., 0., 0., 0., 0., 0., 0.},
        {-14.155112264123755, 0., 0., 0., 0., 0., 0., 0.},
        {-17.97296035885952, -2.859693295451294, 0., 0., 0., 0., 0., 0.},
        {147.12150275711716, -1.41221402718213, 71.68940251302358, 0., 0., 0., 0., 0.},
        {165.43517024871676, -0.4592823456491126, 42.90938336958603, -5.961986721573306, 0., 0., 0., 0.},
        {24.854864614690072, -3.0009227002832186, 47.4931110020768, 5.5814197821558125, -0.6610691825249471, 0., 0., 0.},
        {30.91273214028599, -3.1208243349937974, 77.79954646070892, 34.28646028294783, -19.097331116725623, -28.087943162872662, 0., 0.},
        {37.80277123390563, -3.2571969029072276, 112.26918849496327, 66.9347231244047, -40.06618937091002, -54.66780262877968, -9.48861652309627, 0.}};
    return weights[s][r];
}

// Position of stage s within the step. Stages 6 and 7 are at the same time as stage 5.
constexpr int NTIMES = 6;
HOSTDEVICE constexpr int time_index(int s) {return s < NTIMES ? s : NTIMES - 1;}
HOSTDEVICE constexpr double stage_time(int s) {
    constexpr double times[8] = {0., 0.6358126895828704, 0.4095798393397535, 0.9769306725060716, 0.4288403609558664, 1., 1., 1.};
    return times[s];
}

// Weight of the explicit time derivative in stage s.
HOSTDEVICE constexpr double drift_weight(int s) {
    constexpr double weights[8] = {0.21193756319429014, -0.42387512638858027, -0.3384627126235924, 1.8046452872882734, 2.325825639765069, 0., 0., 0.};
    return weights[s];
}

// Weights of stage s in the three coefficients w_0, w_1, w_2 of the continuous extension: at a fraction t of a step from y0 to y1,
// y = (1 - t) y0 + t (y1 + (1 - t) (w_0 + t (w_1 + t w_2))).
constexpr int NDENSE = 3;
HOSTDEVICE constexpr double dense_weight(int row, int s) {
    constexpr double weights[NDENSE][8] = {
        {25.948786856663858, -2.5579724845846235, 10.433815404888879, -2.3679251022685204, 0.524948541321073, 1.1241088310450404, 0.4272876194431874, -0.17202221070155493},
        {-9.91568850695171, -0.9689944594115154, 3.0438037242978453, -24.495224566215796, 20.176138334709044, 15.98066361424651, -6.789040303419874, -6.710236069923372},
        {11.419903575922262, 2.8879645146136994, 72.92137995996029, 80.12511834622643, -52.072871366152654, -59.78993625266729, -0.15582684282751913, 4.883087185713722}};
    return weights[row][s];
}

// Nodes of a step where its outputs are computed: its start, three of the stages, for which the rates are known, and its end. The continuous extension is a
// polynomial of degree 4, which these 5 points define.
constexpr int NNODES = 5;
HOSTDEVICE constexpr int node_stage(int node) {
    constexpr int stages[NNODES] = {0, 2, 1, 3, 5};
    return stages[node];
}
// Weight of stage s in the difference between the state at a node and that at the start
HOSTDEVICE constexpr double node_weight(int node, int s) {
    const double t = stage_time(node_stage(node));
    return t * (state_weight(END, s) + (1. - t) * (dense_weight(0, s) + t * (dense_weight(1, s) + t * dense_weight(2, s))));
}

}  // namespace rodas5p
}  // namespace ebax
