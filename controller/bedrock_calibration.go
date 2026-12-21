package controller

import (
	"net/http"

	"github.com/QuantumNous/new-api/relay/bedrock"
	"github.com/gin-gonic/gin"
)

// GetBedrockCalibration returns the per-pool, per-model estimate-to-actual
// token calibration table gathered by this instance.
func GetBedrockCalibration(c *gin.Context) {
	c.JSON(http.StatusOK, gin.H{
		"success": true,
		"message": "",
		"data":    bedrock.CalibrationSnapshot(),
	})
}
