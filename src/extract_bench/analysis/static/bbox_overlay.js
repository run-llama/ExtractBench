window.BboxOverlay = (function () {
  var STYLES = {
    gt: { stroke: '#4CAF50', dash: [5, 3], lineWidth: 2 },
    gtExtract: { stroke: '#059669', dash: [5, 3], lineWidth: 2, fill: 'rgba(5, 150, 105, 0.12)' },
    pred: { stroke: '#2196F3', dash: [], lineWidth: 2 },
    predExtract: { stroke: '#2563eb', dash: [], lineWidth: 2, fill: 'rgba(37, 99, 235, 0.12)' },
    predAlt: { stroke: '#9C27B0', dash: [3, 2], lineWidth: 2, fill: 'rgba(156, 39, 176, 0.12)' },
    selectedGt: { stroke: '#ea580c', dash: [], lineWidth: 3, fill: 'rgba(234, 88, 12, 0.18)' },
    selectedPred: { stroke: '#eab308', dash: [], lineWidth: 3, fill: 'rgba(234, 179, 8, 0.22)' },
    selectedPredAlt: { stroke: '#c026d3', dash: [], lineWidth: 3, fill: 'rgba(192, 38, 211, 0.22)' },
  };

  function toRect(bbox, width, height, format) {
    if (!bbox || bbox.length < 4) return null;
    if (format === 'xyxy') {
      return {
        x: bbox[0] * width,
        y: bbox[1] * height,
        w: (bbox[2] - bbox[0]) * width,
        h: (bbox[3] - bbox[1]) * height,
      };
    }
    return {
      x: bbox[0] * width,
      y: bbox[1] * height,
      w: bbox[2] * width,
      h: bbox[3] * height,
    };
  }

  function drawRect(ctx, rect, style) {
    if (!rect || rect.w <= 0 || rect.h <= 0) return;
    ctx.save();
    ctx.setLineDash(style.dash || []);
    ctx.lineWidth = style.lineWidth || 2;
    ctx.strokeStyle = style.stroke || '#2563eb';
    if (style.fill) {
      ctx.fillStyle = style.fill;
      ctx.fillRect(rect.x, rect.y, rect.w, rect.h);
    }
    ctx.strokeRect(rect.x, rect.y, rect.w, rect.h);
    if (style.label) {
      ctx.font = (style.font || '11px var(--font-body, Arial)');
      var tw = ctx.measureText(style.label).width;
      ctx.fillStyle = style.stroke;
      var labelY = style.labelBelow ? Math.min(ctx.canvas.height - 14, rect.y + rect.h) : Math.max(0, rect.y - 14);
      ctx.fillRect(rect.x, labelY, tw + 6, 14);
      ctx.fillStyle = '#fff';
      ctx.fillText(style.label, rect.x + 3, labelY + 11);
    }
    ctx.restore();
  }

  function syncCanvasToImage(overlayCanvas, img) {
    if (!overlayCanvas || !img) return null;
    overlayCanvas.width = img.clientWidth;
    overlayCanvas.height = img.clientHeight;
    return {
      width: overlayCanvas.width,
      height: overlayCanvas.height,
      scale: img.clientWidth / img.naturalWidth,
    };
  }

  function syncCanvasToCanvas(overlayCanvas, baseCanvas) {
    if (!overlayCanvas || !baseCanvas) return null;
    overlayCanvas.width = baseCanvas.width;
    overlayCanvas.height = baseCanvas.height;
    return { width: overlayCanvas.width, height: overlayCanvas.height, scale: 1 };
  }

  function clearCanvas(ctx, canvas) {
    ctx.clearRect(0, 0, canvas.width, canvas.height);
  }

  function drawBoxes(ctx, items, width, height, options) {
    var format = (options && options.format) || 'coco';
    var getBbox = (options && options.getBbox) || function (item) { return item.bbox; };
    var getStyle = options && options.getStyle;
    var filter = options && options.filter;
    items.forEach(function (item) {
      if (filter && !filter(item)) return;
      var bbox = getBbox(item);
      var rect = toRect(bbox, width, height, format);
      var style = getStyle ? getStyle(item) : (options.style || STYLES.pred);
      drawRect(ctx, rect, style);
    });
  }

  function styleForExtractItem(item, layerStyle, selectedField, layer) {
    var isSelected = selectedField && (item.selectionKey ?? item.fieldPath) === selectedField;
    if (isSelected) {
      var selectedStyle = STYLES.selectedPred;
      if (layer === 'gt') selectedStyle = STYLES.selectedGt;
      else if (layer === 'predB') selectedStyle = STYLES.selectedPredAlt;
      if (item.selectionKey != null) {
        var predicted = layer === 'pred';
        return Object.assign({}, selectedStyle, {
          label: (predicted ? 'Pred: ' : 'GT: ') + item.fieldPath,
          labelBelow: predicted,
        });
      }
      return Object.assign({}, selectedStyle, { label: item.fieldPath });
    }
    return layerStyle;
  }

  function drawExtractGroundingOverlay(ctx, width, height, gt, pred, options) {
    var page = options.page;
    var selectedField = options.selectedField;
    var selectedOnly = options.selectedOnly;
    var showGt = options.showGt !== false;
    var showPred = options.showPred !== false;

    function pageFilter(item) {
      if (Number(item.page) !== Number(page) || !item.bbox) return false;
      if (selectedOnly && (item.selectionKey ?? item.fieldPath) !== selectedField) return false;
      return true;
    }

    if (showPred) {
      drawBoxes(ctx, pred || [], width, height, {
        format: 'coco',
        filter: pageFilter,
        getStyle: function (item) {
          return styleForExtractItem(item, STYLES.predExtract, selectedField, 'pred');
        },
      });
    }
    if (showGt) {
      drawBoxes(ctx, gt || [], width, height, {
        format: 'coco',
        filter: pageFilter,
        getStyle: function (item) {
          return styleForExtractItem(item, STYLES.gtExtract, selectedField, 'gt');
        },
      });
    }
  }

  function drawExtractComparisonOverlay(ctx, width, height, gt, predA, predB, options) {
    var page = options.page;
    var selectedField = options.selectedField;
    var selectedOnly = options.selectedOnly;
    var showGt = options.showGt === true;
    var showA = options.showA !== false;
    var showB = options.showB !== false;

    function pageFilter(item) {
      if (Number(item.page) !== Number(page) || !item.bbox) return false;
      if (selectedOnly && item.fieldPath !== selectedField) return false;
      return true;
    }

    // Draw A then B so B (purple) sits above when boxes overlap; GT last if shown.
    if (showA) {
      drawBoxes(ctx, predA || [], width, height, {
        format: 'coco',
        filter: pageFilter,
        getStyle: function (item) {
          return styleForExtractItem(item, STYLES.predExtract, selectedField, 'pred');
        },
      });
    }
    if (showB) {
      drawBoxes(ctx, predB || [], width, height, {
        format: 'coco',
        filter: pageFilter,
        getStyle: function (item) {
          return styleForExtractItem(item, STYLES.predAlt, selectedField, 'predB');
        },
      });
    }
    if (showGt) {
      drawBoxes(ctx, gt || [], width, height, {
        format: 'coco',
        filter: pageFilter,
        getStyle: function (item) {
          return styleForExtractItem(item, STYLES.gtExtract, selectedField, 'gt');
        },
      });
    }
  }

  return {
    STYLES: STYLES,
    toRect: toRect,
    drawRect: drawRect,
    drawBoxes: drawBoxes,
    clearCanvas: clearCanvas,
    syncCanvasToImage: syncCanvasToImage,
    syncCanvasToCanvas: syncCanvasToCanvas,
    drawExtractGroundingOverlay: drawExtractGroundingOverlay,
    drawExtractComparisonOverlay: drawExtractComparisonOverlay,
  };
})();
