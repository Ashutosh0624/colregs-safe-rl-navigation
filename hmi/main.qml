import QtQuick 2.15
import QtQuick.Controls 2.15
import QtQuick.Layouts 1.15

ApplicationWindow {
    id: root
    visible: true
    width: 1400
    height: 900
    title: "COLREGS Ship Navigation HMI — Z3 Safety Verified"
    color: "#0A0E1A"

    readonly property color bgDark:      "#0A0E1A"
    readonly property color bgPanel:     "#111827"
    readonly property color bgCard:      "#1F2937"
    readonly property color accent:      "#3B82F6"
    readonly property color accentGreen: "#10B981"
    readonly property color accentRed:   "#EF4444"
    readonly property color accentYellow:"#F59E0B"
    readonly property color textPrimary: "#F9FAFB"
    readonly property color textSecondary:"#9CA3AF"

    function situationColor(sit) {
        if (sit === "COLLISION")  return accentRed
        if (sit === "HEAD_ON")    return accentRed
        if (sit === "CROSSING")   return accentYellow
        if (sit === "OVERTAKING") return accentYellow
        return accentGreen
    }

    RowLayout {
        anchors.fill: parent
        anchors.margins: 10
        spacing: 10

        // ── LEFT PANEL ────────────────────────────────────────
        ColumnLayout {
            Layout.preferredWidth: 280
            Layout.fillHeight: true
            spacing: 8

            Text { text: "COLREGS NAV HMI"; color: root.accent; font.pixelSize: 18; font.bold: true; font.letterSpacing: 2 }
            Text { text: "Z3 SMT Safety Verified"; color: root.textSecondary; font.pixelSize: 11 }

            // Ownship Status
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

                    Text { text: "OWNSHIP STATUS"; color: root.accent; font.pixelSize: 11; font.bold: true; font.letterSpacing: 1 }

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
                            color: bridge.rudderAngle < -5 ? root.accentGreen : bridge.rudderAngle > 5 ? root.accentRed : root.textPrimary
                            font.pixelSize: 13; font.bold: true
                        }

                        Text { text: "X / Y"; color: root.textSecondary; font.pixelSize: 11 }
                        Text { text: bridge.shipX.toFixed(1) + "L / " + bridge.shipY.toFixed(1) + "L"; color: root.textPrimary; font.pixelSize: 11 }
                    }
                }
            }

            // Navigation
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

                    Text { text: "NAVIGATION"; color: root.accentGreen; font.pixelSize: 11; font.bold: true; font.letterSpacing: 1 }

                    GridLayout {
                        columns: 2
                        columnSpacing: 8
                        rowSpacing: 4

                        Text { text: "DWP"; color: root.textSecondary; font.pixelSize: 11 }
                        Text { text: bridge.dwp.toFixed(2) + "L"; color: bridge.dwp < 0.5 ? root.accentGreen : root.textPrimary; font.pixelSize: 13; font.bold: true }

                        Text { text: "XTE"; color: root.textSecondary; font.pixelSize: 11 }
                        Text { text: bridge.dc.toFixed(2) + "L"; color: root.textPrimary; font.pixelSize: 13 }

                        Text { text: "Course Err"; color: root.textSecondary; font.pixelSize: 11 }
                        Text { text: bridge.chiE.toFixed(1) + "°"; color: root.textPrimary; font.pixelSize: 13 }

                        Text { text: "Steps"; color: root.textSecondary; font.pixelSize: 11 }
                        Text { text: bridge.stepCount.toString(); color: root.textPrimary; font.pixelSize: 13 }
                    }
                }
            }

            // COLREGS Situation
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
                    Text { text: "COLREGS SITUATION"; color: root.textSecondary; font.pixelSize: 11; font.bold: true; font.letterSpacing: 1 }
                    Text { text: bridge.situation; color: root.situationColor(bridge.situation); font.pixelSize: 22; font.bold: true }
                }
            }

            // Z3 Verifier
            Rectangle {
                Layout.fillWidth: true
                height: 130
                color: root.bgCard
                radius: 8
                border.color: "#8B5CF6"
                border.width: 1

                ColumnLayout {
                    anchors.fill: parent
                    anchors.margins: 12
                    spacing: 6

                    Text { text: "Z3 SMT VERIFIER"; color: "#8B5CF6"; font.pixelSize: 11; font.bold: true; font.letterSpacing: 1 }
                    Text { text: "● ACTIVE"; color: root.accentGreen; font.pixelSize: 12; font.bold: true }

                    GridLayout {
                        columns: 2
                        columnSpacing: 8
                        rowSpacing: 4

                        Text { text: "Overrides"; color: root.textSecondary; font.pixelSize: 11 }
                        Text { text: bridge.z3Overrides.toString(); color: bridge.z3Overrides > 0 ? root.accentYellow : root.textPrimary; font.pixelSize: 13; font.bold: true }

                        Text { text: "Overhead"; color: root.textSecondary; font.pixelSize: 11 }
                        Text { text: bridge.z3Overhead.toFixed(2) + " ms"; color: root.textPrimary; font.pixelSize: 13 }
                    }
                }
            }

            // Episode Stats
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

                    Text { text: "EPISODE STATS"; color: root.accentYellow; font.pixelSize: 11; font.bold: true; font.letterSpacing: 1 }

                    GridLayout {
                        columns: 2
                        columnSpacing: 8
                        rowSpacing: 4

                        Text { text: "Reward"; color: root.textSecondary; font.pixelSize: 11 }
                        Text { text: bridge.episodeReward.toFixed(1); color: root.textPrimary; font.pixelSize: 13; font.bold: true }

                        Text { text: "Success Rate"; color: root.textSecondary; font.pixelSize: 11 }
                        Text { text: bridge.successRate.toFixed(1) + "%"; color: root.accentGreen; font.pixelSize: 13; font.bold: true }
                    }
                }
            }

            Item { Layout.fillHeight: true }

            // Success Popup — goal reached!
Rectangle {
    id: successPopup
    visible: bridge.goalReached
    Layout.fillWidth: true
    height: 80
    color: "#064E3B"
    radius: 8
    border.color: "#10B981"
    border.width: 2

    ColumnLayout {
        anchors.centerIn: parent
        spacing: 4

        Text {
            text: "✅ WAYPOINT REACHED!"
            color: "#10B981"
            font.pixelSize: 16
            font.bold: true
            Layout.alignment: Qt.AlignHCenter
        }
        Text {
            text: "New episode in 3 seconds..."
            color: "#6EE7B7"
            font.pixelSize: 11
            Layout.alignment: Qt.AlignHCenter
        }
    }
}

            // Buttons
            RowLayout {
                Layout.fillWidth: true
                spacing: 6

                Button {
                    text: bridge.isRunning ? "⏸ STOP" : "▶ START"
                    Layout.fillWidth: true
                    onClicked: bridge.isRunning ? bridge.stop() : bridge.start()
                    background: Rectangle { color: bridge.isRunning ? root.accentRed : root.accentGreen; radius: 6 }
                    contentItem: Text { text: parent.text; color: "white"; font.bold: true; font.pixelSize: 13; horizontalAlignment: Text.AlignHCenter }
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
            Layout.minimumWidth: 500
            Layout.fillWidth: true
            Layout.fillHeight: true
            color: root.bgPanel
            radius: 8

            Text {
                anchors.top: parent.top
                anchors.horizontalCenter: parent.horizontalCenter
                anchors.topMargin: 10
                text: "NAVIGATION MAP  (1 unit = 1L = 233m)"
                color: root.textSecondary
                font.pixelSize: 11
            }

            Canvas {
                id: mapCanvas
                anchors.fill: parent
                anchors.margins: 30

                property real zoomLevel: 1.0
                property real minZoom: 0.3
                property real maxZoom: 5.0
                property var shipTrail: []
                property var intruderTrail: []
                property int maxTrailLength: 80
                property real offsetX: 0
                property real offsetY: 0

                readonly property real baseScale: Math.min(width, height) / 60.0
                property real scale: baseScale * zoomLevel

                function mapX(x) { return width/2  + (x - offsetX) * scale }
                function mapY(y) { return height/2 - (y - offsetY) * scale }

                Timer {
                    interval: 100
                    running: true
                    repeat: true
                    onTriggered: {
                        var trail = mapCanvas.shipTrail
                        trail.push({ x: bridge.shipX, y: bridge.shipY })
                        if (trail.length > mapCanvas.maxTrailLength) trail.shift()
                        mapCanvas.shipTrail = trail

                        var itrail = mapCanvas.intruderTrail
                        itrail.push({ x: bridge.intruderX, y: bridge.intruderY })
                        if (itrail.length > mapCanvas.maxTrailLength) itrail.shift()
                        mapCanvas.intruderTrail = itrail

                        mapCanvas.offsetX = bridge.shipX
                        mapCanvas.offsetY = bridge.shipY
                        mapCanvas.requestPaint()
                    }
                }

                WheelHandler {
                    onWheel: (event) => {
                        var delta = event.angleDelta.y > 0 ? 1.15 : 0.87
                        mapCanvas.zoomLevel = Math.max(mapCanvas.minZoom, Math.min(mapCanvas.maxZoom, mapCanvas.zoomLevel * delta))
                        mapCanvas.requestPaint()
                    }
                }

                // Zoom buttons
                Column {
                    anchors.right: parent.right
                    anchors.top: parent.top
                    anchors.margins: 8
                    spacing: 4

                    Rectangle {
                        width: 32; height: 32; color: "#1F2937"; radius: 6; border.color: "#3B82F6"; border.width: 1
                        Text { anchors.centerIn: parent; text: "+"; color: "#F9FAFB"; font.pixelSize: 18; font.bold: true }
                        MouseArea { anchors.fill: parent; onClicked: { mapCanvas.zoomLevel = Math.min(mapCanvas.maxZoom, mapCanvas.zoomLevel * 1.3); mapCanvas.requestPaint() } }
                    }

                    Rectangle {
                        width: 32; height: 32; color: "#1F2937"; radius: 6; border.color: "#3B82F6"; border.width: 1
                        Text { anchors.centerIn: parent; text: "−"; color: "#F9FAFB"; font.pixelSize: 18; font.bold: true }
                        MouseArea { anchors.fill: parent; onClicked: { mapCanvas.zoomLevel = Math.max(mapCanvas.minZoom, mapCanvas.zoomLevel / 1.3); mapCanvas.requestPaint() } }
                    }

                    Rectangle {
                        width: 32; height: 32; color: "#1F2937"; radius: 6; border.color: "#3B82F6"; border.width: 1
                        Text { anchors.centerIn: parent; text: "⊙"; color: "#F9FAFB"; font.pixelSize: 14 }
                        MouseArea { anchors.fill: parent; onClicked: { mapCanvas.zoomLevel = 1.0; mapCanvas.shipTrail = []; mapCanvas.intruderTrail = []; mapCanvas.requestPaint() } }
                    }
                }

                Text {
                    anchors.right: parent.right
                    anchors.bottom: parent.bottom
                    anchors.margins: 8
                    text: "Zoom: " + mapCanvas.zoomLevel.toFixed(1) + "x"
                    color: "#6B7280"; font.pixelSize: 10
                }

                onPaint: {
                    var ctx = getContext("2d")
                    ctx.clearRect(0, 0, width, height)

                    ctx.fillStyle = "#0D1117"
                    ctx.fillRect(0, 0, width, height)

                    // Grid
                    var gridSpacing = 5
                    var startX = Math.floor((offsetX - width/(2*scale)) / gridSpacing) * gridSpacing
                    var startY = Math.floor((offsetY - height/(2*scale)) / gridSpacing) * gridSpacing

                    ctx.strokeStyle = "rgba(31,41,55,0.8)"
                    ctx.lineWidth = 0.5
                    for (var gx = startX; gx < startX + width/scale + gridSpacing; gx += gridSpacing) {
                        ctx.beginPath(); ctx.moveTo(mapX(gx), 0); ctx.lineTo(mapX(gx), height); ctx.stroke()
                    }
                    for (var gy = startY; gy < startY + height/scale + gridSpacing; gy += gridSpacing) {
                        ctx.beginPath(); ctx.moveTo(0, mapY(gy)); ctx.lineTo(width, mapY(gy)); ctx.stroke()
                    }

                    // Origin
                    var ox = mapX(0), oy = mapY(0)
                    ctx.fillStyle = "rgba(107,114,128,0.5)"
                    ctx.beginPath(); ctx.arc(ox, oy, 3, 0, Math.PI*2); ctx.fill()
                    ctx.fillStyle = "#4B5563"; ctx.font = "9px monospace"; ctx.fillText("(0,0)", ox+4, oy+4)

                    // Path line
                    var gxp = mapX(bridge.goalX), gyp = mapY(bridge.goalY)
                    ctx.beginPath(); ctx.moveTo(mapX(0), mapY(0)); ctx.lineTo(gxp, gyp)
                    ctx.strokeStyle = "rgba(16,185,129,0.15)"; ctx.lineWidth = 1.5; ctx.setLineDash([8,4]); ctx.stroke(); ctx.setLineDash([])

                    // Intruder trail
                    var itrail = mapCanvas.intruderTrail
                    if (itrail.length > 1) {
                        ctx.beginPath(); ctx.moveTo(mapX(itrail[0].x), mapY(itrail[0].y))
                        for (var it = 1; it < itrail.length; it++) ctx.lineTo(mapX(itrail[it].x), mapY(itrail[it].y))
                        ctx.strokeStyle = "rgba(239,68,68,0.3)"; ctx.lineWidth = 1.5; ctx.stroke()
                    }

                    // Ship trail (fading)
                    var trail = mapCanvas.shipTrail
                    if (trail.length > 1) {
                        for (var ti = 1; ti < trail.length; ti++) {
                            var alpha = ti / trail.length
                            ctx.beginPath()
                            ctx.moveTo(mapX(trail[ti-1].x), mapY(trail[ti-1].y))
                            ctx.lineTo(mapX(trail[ti].x),   mapY(trail[ti].y))
                            ctx.strokeStyle = "rgba(59,130,246," + (alpha * 0.7) + ")"
                            ctx.lineWidth = alpha * 2.5; ctx.stroke()
                        }
                    }

                    // Waypoint
                    ctx.beginPath(); ctx.arc(gxp, gyp, 0.5*scale, 0, Math.PI*2)
                    ctx.strokeStyle = "#10B981"; ctx.lineWidth = 2; ctx.setLineDash([4,4]); ctx.stroke(); ctx.setLineDash([])
                    ctx.beginPath(); ctx.arc(gxp, gyp, 0.8*scale, 0, Math.PI*2)
                    ctx.strokeStyle = "rgba(16,185,129,0.2)"; ctx.lineWidth = 1; ctx.stroke()
                    ctx.fillStyle = "#10B981"; ctx.beginPath(); ctx.arc(gxp, gyp, 5, 0, Math.PI*2); ctx.fill()
                    ctx.fillStyle = "#10B981"; ctx.font = "bold 10px monospace"; ctx.fillText("⚑ WAYPOINT", gxp+8, gyp-4)
                    ctx.fillStyle = "#6EE7B7"; ctx.font = "9px monospace"; ctx.fillText(bridge.dwp.toFixed(1)+"L away", gxp+8, gyp+8)

                    // Intruder safety radius
                    var ixp = mapX(bridge.intruderX), iyp = mapY(bridge.intruderY)
                    ctx.beginPath(); ctx.arc(ixp, iyp, 2.0*scale, 0, Math.PI*2)
                    ctx.strokeStyle = "rgba(239,68,68,0.15)"; ctx.lineWidth = 1; ctx.setLineDash([3,3]); ctx.stroke(); ctx.setLineDash([])

                    // Intruder vessel
                    var ihead = -bridge.intruderHeading * Math.PI / 180.0
                    ctx.save(); ctx.translate(ixp, iyp); ctx.rotate(ihead)
                    ctx.beginPath(); ctx.moveTo(0,-10); ctx.lineTo(-5,-2); ctx.lineTo(-4,6); ctx.lineTo(4,6); ctx.lineTo(5,-2); ctx.closePath()
                    ctx.fillStyle = "#EF4444"; ctx.fill(); ctx.strokeStyle = "#FCA5A5"; ctx.lineWidth = 1; ctx.stroke()
                    ctx.beginPath(); ctx.moveTo(0,0); ctx.lineTo(0,-20)
                    ctx.strokeStyle = "rgba(252,165,165,0.6)"; ctx.lineWidth = 1; ctx.stroke()
                    ctx.restore()
                    ctx.fillStyle = "#FCA5A5"; ctx.font = "bold 10px monospace"; ctx.fillText("▲ INTRUDER", ixp+10, iyp-4)

                    // Ownship
                    var sxp = mapX(bridge.shipX), syp = mapY(bridge.shipY)
                    var shead = -bridge.shipHeading * Math.PI / 180.0

                    if (bridge.situation !== "SAFE") {
                        ctx.beginPath(); ctx.arc(sxp, syp, 25, 0, Math.PI*2)
                        ctx.strokeStyle = (bridge.situation === "HEAD_ON" || bridge.situation === "COLLISION") ? "rgba(239,68,68,0.6)" : "rgba(245,158,11,0.6)"
                        ctx.lineWidth = 2; ctx.stroke()
                    }

                    ctx.save(); ctx.translate(sxp, syp); ctx.rotate(shead)
                    ctx.beginPath(); ctx.moveTo(0,-14); ctx.lineTo(-6,-4); ctx.lineTo(-5,8); ctx.lineTo(5,8); ctx.lineTo(6,-4); ctx.closePath()
                    ctx.fillStyle = "#3B82F6"; ctx.fill(); ctx.strokeStyle = "#93C5FD"; ctx.lineWidth = 1.5; ctx.stroke()
                    ctx.beginPath(); ctx.moveTo(0,0); ctx.lineTo(0,-28)
                    ctx.strokeStyle = "rgba(147,197,253,0.8)"; ctx.lineWidth = 1.5; ctx.stroke()
                    var rudRad = bridge.rudderAngle * Math.PI / 180.0
                    ctx.beginPath(); ctx.moveTo(0,8); ctx.lineTo(Math.sin(rudRad)*8, 8+Math.cos(rudRad)*8)
                    ctx.strokeStyle = bridge.rudderAngle < -5 ? "#10B981" : bridge.rudderAngle > 5 ? "#EF4444" : "#6B7280"
                    ctx.lineWidth = 2; ctx.stroke()
                    ctx.restore()

                    ctx.fillStyle = "#93C5FD"; ctx.font = "bold 11px monospace"; ctx.fillText("◆ OWNSHIP", sxp+12, syp-4)
                    ctx.fillStyle = "#6B7280"; ctx.font = "9px monospace"
                    ctx.fillText(bridge.shipHeading.toFixed(0)+"° | "+bridge.shipSpeed.toFixed(0)+"kn", sxp+12, syp+8)

                    // Compass rose
                    var crx = 50, cry = 50, crr = 25
                    ctx.fillStyle = "rgba(17,24,39,0.7)"; ctx.beginPath(); ctx.arc(crx, cry, crr, 0, Math.PI*2); ctx.fill()
                    ctx.beginPath(); ctx.arc(crx, cry, crr, 0, Math.PI*2)
                    ctx.strokeStyle = "rgba(59,130,246,0.3)"; ctx.lineWidth = 1; ctx.stroke()
                    var dirs = [["N",0],["E",90],["S",180],["W",270]]
                    dirs.forEach(function(d) {
                        var a = d[1]*Math.PI/180 - Math.PI/2
                        ctx.fillStyle = d[0]==="N" ? "#EF4444" : "#9CA3AF"
                        ctx.font = "bold 9px monospace"
                        ctx.fillText(d[0], crx + Math.cos(a)*(crr-8) - 3, cry + Math.sin(a)*(crr-8) + 3)
                    })
                    var ha = (bridge.shipHeading - 90) * Math.PI / 180
                    ctx.beginPath(); ctx.moveTo(crx+Math.cos(ha)*crr*0.7, cry+Math.sin(ha)*crr*0.7)
                    ctx.lineTo(crx-Math.cos(ha)*crr*0.4, cry-Math.sin(ha)*crr*0.4)
                    ctx.strokeStyle = "#3B82F6"; ctx.lineWidth = 2; ctx.stroke()

                    // Scale bar
                    ctx.fillStyle = "#6B7280"; ctx.font = "9px monospace"
                    ctx.fillText("5L = 1.2km", 20, height-15)
                    ctx.beginPath(); ctx.moveTo(20, height-23); ctx.lineTo(20+5*scale, height-23)
                    ctx.strokeStyle = "#6B7280"; ctx.lineWidth = 2; ctx.stroke()

                    // Coordinates
                    ctx.fillStyle = "#374151"; ctx.font = "9px monospace"
                    ctx.fillText("Ship: ("+bridge.shipX.toFixed(1)+"L, "+bridge.shipY.toFixed(1)+"L)", width/2-70, height-8)
                }
            }
        }
    }
}