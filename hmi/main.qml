// main.qml
// COLREGS Ship Navigation HMI Dashboard
//
// Real-time visualization of:
//   - Ship position and heading
//   - Intruder vessel position
//   - Waypoint
//   - COLREGS situation
//   - Z3 safety verifier status
//
// Author: Ashutosh Kumar Tiwari
// Date:   26th July 2026

import QtQuick 2.15
import QtQuick.Controls 2.15
import QtQuick.Layouts 1.15

ApplicationWindow {
    id: root
    visible: true
    width: 1200
    height: 800
    title: "COLREGS Ship Navigation HMI — Z3 Safety Verified"
    color: "#0A0E1A"  // Dark navy background

    // ── Fonts ─────────────────────────────────────────────────
    FontLoader { id: monoFont; source: "qrc:/fonts/RobotoMono.ttf" }

    // ── Color Scheme ──────────────────────────────────────────
    readonly property color bgDark:    "#0A0E1A"
    readonly property color bgPanel:   "#111827"
    readonly property color bgCard:    "#1F2937"
    readonly property color accent:    "#3B82F6"   // Blue
    readonly property color accentGreen: "#10B981"
    readonly property color accentRed:   "#EF4444"
    readonly property color accentYellow:"#F59E0B"
    readonly property color textPrimary: "#F9FAFB"
    readonly property color textSecondary:"#9CA3AF"

    // ── Situation Color ───────────────────────────────────────
    function situationColor(sit) {
        if (sit === "COLLISION")  return accentRed
        if (sit === "HEAD_ON")    return accentRed
        if (sit === "CROSSING")   return accentYellow
        if (sit === "OVERTAKING") return accentYellow
        return accentGreen
    }

    // ── Main Layout ───────────────────────────────────────────
    RowLayout {
        anchors.fill: parent
        anchors.margins: 10
        spacing: 10

        // ── LEFT PANEL — Status Cards ─────────────────────────
        ColumnLayout {
            Layout.preferredWidth: 260
            Layout.fillHeight: true
            spacing: 8

            // Title
            Text {
                text: "COLREGS NAV HMI"
                color: root.accent
                font.pixelSize: 18
                font.bold: true
                font.letterSpacing: 2
            }

            Text {
                text: "Z3 SMT Safety Verified"
                color: root.textSecondary
                font.pixelSize: 11
            }

            // ── Ship Status Card ──────────────────────────────
            Rectangle {
                Layout.fillWidth: true
                height: 160
                color: root.bgCard
                radius: 8
                border.color: root.accent
                border.width: 1

                ColumnLayout {
                    anchors.fill: parent
                    anchors.margins: 12
                    spacing: 6

                    Text {
                        text: "OWNSHIP STATUS"
                        color: root.accent
                        font.pixelSize: 11
                        font.bold: true
                        font.letterSpacing: 1
                    }

                    GridLayout {
                        columns: 2
                        columnSpacing: 8
                        rowSpacing: 4

                        Text { text: "Speed";   color: root.textSecondary; font.pixelSize: 11 }
                        Text { text: bridge.shipSpeed.toFixed(1) + " kn"; color: root.textPrimary; font.pixelSize: 13; font.bold: true }

                        Text { text: "Heading"; color: root.textSecondary; font.pixelSize: 11 }
                        Text { text: bridge.shipHeading.toFixed(1) + "°"; color: root.textPrimary; font.pixelSize: 13; font.bold: true }

                        Text { text: "Rudder";  color: root.textSecondary; font.pixelSize: 11 }
                        Text {
                            text: bridge.rudderAngle.toFixed(1) + "°"
                            color: bridge.rudderAngle < -5 ? root.accentGreen :
                                   bridge.rudderAngle > 5  ? root.accentRed   : root.textPrimary
                            font.pixelSize: 13
                            font.bold: true
                        }

                        Text { text: "X / Y";   color: root.textSecondary; font.pixelSize: 11 }
                        Text { text: bridge.shipX.toFixed(1) + "L / " + bridge.shipY.toFixed(1) + "L"; color: root.textPrimary; font.pixelSize: 11 }
                    }
                }
            }

            // ── Navigation Card ───────────────────────────────
            Rectangle {
                Layout.fillWidth: true
                height: 140
                color: root.bgCard
                radius: 8
                border.color: root.accentGreen
                border.width: 1

                ColumnLayout {
                    anchors.fill: parent
                    anchors.margins: 12
                    spacing: 6

                    Text {
                        text: "NAVIGATION"
                        color: root.accentGreen
                        font.pixelSize: 11
                        font.bold: true
                        font.letterSpacing: 1
                    }

                    GridLayout {
                        columns: 2
                        columnSpacing: 8
                        rowSpacing: 4

                        Text { text: "DWP";    color: root.textSecondary; font.pixelSize: 11 }
                        Text {
                            text: bridge.dwp.toFixed(2) + "L"
                            color: bridge.dwp < 0.5 ? root.accentGreen : root.textPrimary
                            font.pixelSize: 13; font.bold: true
                        }

                        Text { text: "XTE";    color: root.textSecondary; font.pixelSize: 11 }
                        Text { text: bridge.dc.toFixed(2) + "L";  color: root.textPrimary; font.pixelSize: 13 }

                        Text { text: "Course Err"; color: root.textSecondary; font.pixelSize: 11 }
                        Text { text: bridge.chiE.toFixed(1) + "°"; color: root.textPrimary; font.pixelSize: 13 }

                        Text { text: "Steps";  color: root.textSecondary; font.pixelSize: 11 }
                        Text { text: bridge.stepCount.toString(); color: root.textPrimary; font.pixelSize: 13 }
                    }
                }
            }

            // ── COLREGS Status Card ───────────────────────────
            Rectangle {
                Layout.fillWidth: true
                height: 100
                color: root.bgCard
                radius: 8
                border.color: root.situationColor(bridge.situation)
                border.width: 2

                ColumnLayout {
                    anchors.fill: parent
                    anchors.margins: 12
                    spacing: 6

                    Text {
                        text: "COLREGS SITUATION"
                        color: root.textSecondary
                        font.pixelSize: 11
                        font.bold: true
                        font.letterSpacing: 1
                    }

                    Text {
                        text: bridge.situation
                        color: root.situationColor(bridge.situation)
                        font.pixelSize: 22
                        font.bold: true
                    }
                }
            }

            // ── Z3 Verifier Card ──────────────────────────────
            Rectangle {
                Layout.fillWidth: true
                height: 130
                color: root.bgCard
                radius: 8
                border.color: "#8B5CF6"   // Purple
                border.width: 1

                ColumnLayout {
                    anchors.fill: parent
                    anchors.margins: 12
                    spacing: 6

                    Text {
                        text: "Z3 SMT VERIFIER"
                        color: "#8B5CF6"
                        font.pixelSize: 11
                        font.bold: true
                        font.letterSpacing: 1
                    }

                    Text {
                        text: "● ACTIVE"
                        color: root.accentGreen
                        font.pixelSize: 12
                        font.bold: true
                    }

                    GridLayout {
                        columns: 2
                        columnSpacing: 8
                        rowSpacing: 4

                        Text { text: "Overrides"; color: root.textSecondary; font.pixelSize: 11 }
                        Text {
                            text: bridge.z3Overrides.toString()
                            color: bridge.z3Overrides > 0 ? root.accentYellow : root.textPrimary
                            font.pixelSize: 13; font.bold: true
                        }

                        Text { text: "Overhead";  color: root.textSecondary; font.pixelSize: 11 }
                        Text { text: bridge.z3Overhead.toFixed(2) + " ms"; color: root.textPrimary; font.pixelSize: 13 }
                    }
                }
            }

            // ── Episode Stats Card ────────────────────────────
            Rectangle {
                Layout.fillWidth: true
                height: 100
                color: root.bgCard
                radius: 8
                border.color: root.accentYellow
                border.width: 1

                ColumnLayout {
                    anchors.fill: parent
                    anchors.margins: 12
                    spacing: 6

                    Text {
                        text: "EPISODE STATS"
                        color: root.accentYellow
                        font.pixelSize: 11
                        font.bold: true
                        font.letterSpacing: 1
                    }

                    GridLayout {
                        columns: 2
                        columnSpacing: 8
                        rowSpacing: 4

                        Text { text: "Reward";       color: root.textSecondary; font.pixelSize: 11 }
                        Text { text: bridge.episodeReward.toFixed(1); color: root.textPrimary; font.pixelSize: 13; font.bold: true }

                        Text { text: "Success Rate"; color: root.textSecondary; font.pixelSize: 11 }
                        Text { text: bridge.successRate.toFixed(1) + "%"; color: root.accentGreen; font.pixelSize: 13; font.bold: true }
                    }
                }
            }

            Item { Layout.fillHeight: true }

            // ── Control Buttons ───────────────────────────────
            RowLayout {
                Layout.fillWidth: true
                spacing: 6

                Button {
                    text: bridge.isRunning ? "⏸ STOP" : "▶ START"
                    Layout.fillWidth: true
                    onClicked: bridge.isRunning ? bridge.stop() : bridge.start()
                    background: Rectangle {
                        color: bridge.isRunning ? root.accentRed : root.accentGreen
                        radius: 6
                    }
                    contentItem: Text {
                        text: parent.text
                        color: "white"
                        font.bold: true
                        font.pixelSize: 13
                        horizontalAlignment: Text.AlignHCenter
                    }
                }

                Button {
                    text: "↺ RESET"
                    Layout.preferredWidth: 80
                    onClicked: bridge.reset()
                    background: Rectangle { color: root.bgCard; radius: 6; border.color: root.accent; border.width: 1 }
                    contentItem: Text { text: parent.text; color: root.accent; font.bold: true; font.pixelSize: 12; horizontalAlignment: Text.AlignHCenter }
                }
            }
        }

        // ── RIGHT PANEL — Navigation Map ──────────────────────
        Rectangle {
            Layout.fillWidth: true
            Layout.fillHeight: true
            color: root.bgPanel
            radius: 8
            border.color: root.bgCard
            border.width: 1

            // Map title
            Text {
                anchors.top: parent.top
                anchors.horizontalCenter: parent.horizontalCenter
                anchors.topMargin: 10
                text: "NAVIGATION MAP  (1 unit = 1L = 233m)"
                color: root.textSecondary
                font.pixelSize: 11
            }

            // ── Canvas — 2D Map ───────────────────────────────
            Canvas {
                id: mapCanvas
                anchors.fill: parent
                anchors.margins: 30

                // Map parameters
                readonly property real scale: Math.min(width, height) / 60.0
                readonly property real cx: width / 2
                readonly property real cy: height / 2

                function mapX(x) { return cx + x * scale }
                function mapY(y) { return cy - y * scale }  // flip Y

                // Redraw when any ship property changes
                Connections {
                    target: bridge
                    function onShipXChanged()       { mapCanvas.requestPaint() }
                    function onShipYChanged()        { mapCanvas.requestPaint() }
                    function onIntruderXChanged()    { mapCanvas.requestPaint() }
                    function onGoalXChanged()        { mapCanvas.requestPaint() }
                    function onSituationChanged()    { mapCanvas.requestPaint() }
                }

                onPaint: {
                    var ctx = getContext("2d")
                    ctx.clearRect(0, 0, width, height)

                    // Background
                    ctx.fillStyle = "#0D1117"
                    ctx.fillRect(0, 0, width, height)

                    // Grid
                    ctx.strokeStyle = "#1F2937"
                    ctx.lineWidth = 0.5
                    for (var i = -30; i <= 30; i += 5) {
                        ctx.beginPath()
                        ctx.moveTo(mapX(i), mapY(-30))
                        ctx.lineTo(mapX(i), mapY(30))
                        ctx.stroke()
                        ctx.beginPath()
                        ctx.moveTo(mapX(-30), mapY(i))
                        ctx.lineTo(mapX(30),  mapY(i))
                        ctx.stroke()
                    }

                    // Origin cross
                    ctx.strokeStyle = "#374151"
                    ctx.lineWidth = 1
                    ctx.beginPath()
                    ctx.moveTo(mapX(-30), mapY(0))
                    ctx.lineTo(mapX(30),  mapY(0))
                    ctx.stroke()
                    ctx.beginPath()
                    ctx.moveTo(mapX(0), mapY(-30))
                    ctx.lineTo(mapX(0), mapY(30))
                    ctx.stroke()

                    // ── Goal Waypoint ─────────────────────────
                    var gx = mapX(bridge.goalX)
                    var gy = mapY(bridge.goalY)
                    // Goal circle
                    ctx.beginPath()
                    ctx.arc(gx, gy, 0.5 * scale, 0, Math.PI * 2)
                    ctx.strokeStyle = "#10B981"
                    ctx.lineWidth = 2
                    ctx.setLineDash([4, 4])
                    ctx.stroke()
                    ctx.setLineDash([])
                    // Goal marker
                    ctx.fillStyle = "#10B981"
                    ctx.beginPath()
                    ctx.arc(gx, gy, 4, 0, Math.PI * 2)
                    ctx.fill()
                    // Goal label
                    ctx.fillStyle = "#10B981"
                    ctx.font = "10px monospace"
                    ctx.fillText("WAYPOINT", gx + 6, gy - 4)

                    // ── Path line ─────────────────────────────
                    ctx.beginPath()
                    ctx.moveTo(mapX(0), mapY(0))
                    ctx.lineTo(gx, gy)
                    ctx.strokeStyle = "#1F4E3D"
                    ctx.lineWidth = 1
                    ctx.setLineDash([6, 3])
                    ctx.stroke()
                    ctx.setLineDash([])

                    // ── Intruder Vessel ───────────────────────
                    var ix = mapX(bridge.intruderX)
                    var iy = mapY(bridge.intruderY)
                    var ihead = -bridge.intruderHeading * Math.PI / 180.0

                    ctx.save()
                    ctx.translate(ix, iy)
                    ctx.rotate(ihead)
                    // Intruder ship shape (triangle)
                    ctx.beginPath()
                    ctx.moveTo(0, -8)
                    ctx.lineTo(-5, 5)
                    ctx.lineTo(5, 5)
                    ctx.closePath()
                    ctx.fillStyle = "#EF4444"
                    ctx.fill()
                    ctx.strokeStyle = "#FCA5A5"
                    ctx.lineWidth = 1
                    ctx.stroke()
                    ctx.restore()

                    // Intruder label
                    ctx.fillStyle = "#EF4444"
                    ctx.font = "10px monospace"
                    ctx.fillText("INTRUDER", ix + 8, iy - 4)

                    // Safety radius around intruder
                    ctx.beginPath()
                    ctx.arc(ix, iy, 2.0 * scale, 0, Math.PI * 2)
                    ctx.strokeStyle = "rgba(239,68,68,0.2)"
                    ctx.lineWidth = 1
                    ctx.setLineDash([3, 3])
                    ctx.stroke()
                    ctx.setLineDash([])

                    // ── Ownship ───────────────────────────────
                    var sx = mapX(bridge.shipX)
                    var sy = mapY(bridge.shipY)
                    var shead = -bridge.shipHeading * Math.PI / 180.0

                    ctx.save()
                    ctx.translate(sx, sy)
                    ctx.rotate(shead)
                    // Ship shape (larger triangle)
                    ctx.beginPath()
                    ctx.moveTo(0, -12)
                    ctx.lineTo(-6, 8)
                    ctx.lineTo(6, 8)
                    ctx.closePath()
                    ctx.fillStyle = "#3B82F6"
                    ctx.fill()
                    ctx.strokeStyle = "#93C5FD"
                    ctx.lineWidth = 1.5
                    ctx.stroke()
                    ctx.restore()

                    // Ownship label
                    ctx.fillStyle = "#3B82F6"
                    ctx.font = "bold 11px monospace"
                    ctx.fillText("OWNSHIP", sx + 10, sy - 4)

                    // COLREGS situation indicator
                    if (bridge.situation !== "SAFE") {
                        ctx.beginPath()
                        ctx.arc(sx, sy, 20, 0, Math.PI * 2)
                        var sitColor = bridge.situation === "HEAD_ON" || 
                                       bridge.situation === "COLLISION" 
                                       ? "rgba(239,68,68,0.3)" 
                                       : "rgba(245,158,11,0.3)"
                        ctx.strokeStyle = sitColor
                        ctx.lineWidth = 2
                        ctx.stroke()
                    }

                    // Scale bar
                    ctx.fillStyle = "#6B7280"
                    ctx.font = "9px monospace"
                    ctx.fillText("5L", 20, height - 10)
                    ctx.beginPath()
                    ctx.moveTo(20, height - 18)
                    ctx.lineTo(20 + 5 * scale, height - 18)
                    ctx.strokeStyle = "#6B7280"
                    ctx.lineWidth = 1
                    ctx.stroke()
                }
            }
        }
    }
}