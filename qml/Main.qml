import QtQuick
import QtQuick.Controls
import QtQuick.Dialogs
import QtQuick.Layouts

ApplicationWindow {
    width: 1280
    height: 820
    visible: true
    title: "E-Nose SPS Dashboard"

    FileDialog {
        id: fileDialog
        title: "Buka unified CSV"
        nameFilters: ["Unified CSV (*.csv)"]
        onAccepted: controller.openFile(selectedFile)
    }

    ColumnLayout {
        anchors.fill: parent
        spacing: 8

        ToolBar {
            Layout.fillWidth: true
            RowLayout {
                anchors.fill: parent
                ToolButton { text: "Buka CSV"; onClicked: fileDialog.open() }
                Label { text: controller.fileName || "Belum ada file" }
                Item { Layout.fillWidth: true }
                Label { text: "Validasi:" }
                Label { text: controller.validation; elide: Text.ElideRight; Layout.maximumWidth: 650 }
            }
        }

        Frame {
            Layout.fillWidth: true
            RowLayout {
                anchors.fill: parent
                Label { text: "Channel" }
                ComboBox {
                    model: controller.channels
                    onActivated: index => controller.setChannel(currentText)
                }
                Label { text: "Engine" }
                ComboBox {
                    model: ["python", "rust"]
                    onActivated: index => controller.setEngine(currentText)
                }
                Label { text: "Filter" }
                ComboBox {
                    model: ["Savitzky-Golay", "Median", "Butterworth"]
                    onActivated: index => controller.setFilter(currentText)
                }
                CheckBox {
                    text: "Baseline"
                    checked: true
                    onToggled: controller.setBaseline(checked)
                }
                CheckBox {
                    text: "Zero-phase"
                    checked: true
                    onToggled: controller.setZeroPhase(checked)
                }
                Label { text: "Window" }
                ComboBox {
                    model: ["hann", "hamming", "rectangular"]
                    onActivated: index => controller.setWindow(currentText)
                }
                Label { text: "T (s)" }
                SpinBox {
                    from: 1
                    to: 300
                    value: 30
                    onValueChanged: controller.setT(value)
                }
            }
        }

        GridLayout {
            Layout.fillWidth: true
            Layout.fillHeight: true
            columns: 2
            rowSpacing: 8
            columnSpacing: 8

            Frame { Layout.fillWidth: true; Layout.fillHeight: true; Plot { anchors.fill: parent; series: controller.measured; otherSeries: controller.processed; lineColor: "#1976d2"; otherColor: "#d32f2f"; label: "Time domain" } }
            Frame { Layout.fillWidth: true; Layout.fillHeight: true; Plot { anchors.fill: parent; series: controller.spectrum; otherSeries: controller.filteredSpectrum; lineColor: "#1976d2"; otherColor: "#d32f2f"; label: "Spectrum before/after" } }
            Frame { Layout.fillWidth: true; Layout.fillHeight: true; Plot { anchors.fill: parent; series: controller.filterResponse; lineColor: "#6a1b9a"; label: "Filter magnitude" } }
            Frame {
                Layout.fillWidth: true
                Layout.fillHeight: true
                ColumnLayout {
                    anchors.fill: parent
                    anchors.margins: 12
                    Label { text: "Features"; font.bold: true }
                    TextArea {
                        Layout.fillWidth: true
                        Layout.fillHeight: true
                        readOnly: true
                        text: controller.features
                        wrapMode: Text.WordWrap
                    }
                }
            }
        }
    }
}
