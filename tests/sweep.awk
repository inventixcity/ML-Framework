# Checks a seed sweep against the export of one of its seeds and recomputes
# the mean, median and max rows from the per-seed rows.
function field(line, key) {
    return match(line, "\"" key "\":[0-9.]+") ? substr(line, RSTART + length(key) + 3, RLENGTH - length(key) - 3) : ""
}
function median(col,    i, j, t, a) {
    for (i = 1; i <= rows; i++) a[i] = v[i, col]
    for (i = 2; i <= rows; i++)
        for (j = i; j > 1 && a[j - 1] > a[j]; j--) { t = a[j]; a[j] = a[j - 1]; a[j - 1] = t }
    return (a[int((rows + 1) / 2)] + a[int(rows / 2) + 1]) / 2
}
function close_to(x, y) { return x - y < 1e-3 && y - x < 1e-3 }
FNR == NR {
    seed = field($0, "seed")
    want = field($0, "grid_flips") "," field($0, "point_flips") "," \
           field($0, "fp32_test_acc") "," field($0, "int8_test_acc")
    next
}
FNR == 1 { ok = $0 == "seed,grid_flips,point_flips,fp32_test_acc,int8_test_acc"; FS = ","; next }
$1 ~ /^[0-9]+$/ {
    split($0, f, ",")
    ok = ok && NF == 5 && !summary && (rows == 0 || $1 == last + 1)
    last = $1
    rows++
    for (c = 2; c <= 5; c++) v[rows, c] = f[c]
    if ($1 == seed) matched = $2 "," $3 "," $4 "," $5 == want
    next
}
{ summary++; split($0, f, ","); s[$1] = $0; for (c = 2; c <= 5; c++) got[$1, c] = f[c] }
END {
    ok = ok && rows > 1 && matched && summary == 3
    for (c = 2; ok && c <= 5; c++) {
        sum = 0; max = v[1, c]
        for (i = 1; i <= rows; i++) { sum += v[i, c]; if (v[i, c] > max) max = v[i, c] }
        ok = close_to(got["mean", c], sum / rows) && close_to(got["median", c], median(c)) &&
             close_to(got["max", c], max)
    }
    print (ok ? "PASS" : "FAIL"), "moons seed sweep"
    exit !ok
}
