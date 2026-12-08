import QtQuick

Canvas {
    id: root
    property var series: []
    property var otherSeries: []
    property string label: ""
    property color lineColor: "#1976d2"
    property color otherColor: "#d32f2f"

    onSeriesChanged: requestPaint()
    onOtherSeriesChanged: requestPaint()
    onWidthChanged: requestPaint()
    onHeightChanged: requestPaint()

    Text {
        anchors.right: parent.right
        anchors.top: parent.top
        text: root.label
        color: "#5f6368"
        font.pixelSize: 11
    }

    onPaint: {
        var ctx = getContext("2d")
        ctx.reset()
        ctx.fillStyle = "#ffffff"
        ctx.fillRect(0, 0, width, height)
        ctx.strokeStyle = "#dfe3e8"
        ctx.lineWidth = 1
        for (var i = 0; i <= 4; i++) {
            var y = 20 + i * (height - 40) / 4
            ctx.beginPath(); ctx.moveTo(40, y); ctx.lineTo(width - 12, y); ctx.stroke()
        }

        function draw(values, color) {
            if (!values || values.length < 2) return
            var min = values[0], max = values[0]
            for (var j = 1; j < values.length; j++) {
                min = Math.min(min, values[j]); max = Math.max(max, values[j])
            }
            if (max === min) max = min + 1
            ctx.strokeStyle = color
            ctx.lineWidth = 2
            ctx.beginPath()
            for (var k = 0; k < values.length; k++) {
                var x = 40 + k * (width - 52) / (values.length - 1)
                var py = 20 + (max - values[k]) * (height - 40) / (max - min)
                if (k === 0) ctx.moveTo(x, py); else ctx.lineTo(x, py)
            }
            ctx.stroke()
        }
        draw(root.series, root.lineColor)
        draw(root.otherSeries, root.otherColor)
    }
}
