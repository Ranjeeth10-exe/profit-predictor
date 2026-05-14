async function predictProfit() {

    const rd = document.getElementById("rd").value;
    const admin = document.getElementById("admin").value;
    const marketing = document.getElementById("marketing").value;
    const state = document.getElementById("state").value;

    const response = await fetch("/api/predict", {

        method: "POST",

        headers: {
            "Content-Type": "application/json"
        },

        body: JSON.stringify({
            rd_spend: rd,
            administration: admin,
            marketing_spend: marketing,
            state: state
        })

    });

    const data = await response.json();

    document.getElementById("result").innerHTML =
        "Predicted Profit : $" + data.predicted_profit;

}