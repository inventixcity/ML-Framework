# MSE below 1/16 on four samples puts every prediction on the correct side of 0.5.
$1 == "epoch" && $3 == "MSE" && $4 ~ /^[0-9]+[.][0-9]+$/ {
    if ($2 == 0) initial = $4
    if ($2 == 1500 && $4 < 0.02 && $4 < initial / 10) learned = 1
}
END {
    print (learned ? "PASS" : "FAIL"), "XOR convergence"
    exit !learned
}
