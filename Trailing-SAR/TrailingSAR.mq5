//+------------------------------------------------------------------+
//|                                                  TrailingSAR.mq5 |
//|  Трейлинг-стоп по индикатору Parabolic SAR для одной позиции     |
//+------------------------------------------------------------------+
#property copyright   "Stas126"
#property version     "1.00"
#property description "Переносит стоп-лосс за точками Parabolic SAR"

#include <Trade\Trade.mqh>
CTrade trade;

//--- настройки
input group "=== Parabolic SAR ==="
input double InpSarStep    = 0.02;  // Шаг SAR (Step)
input double InpSarMax     = 0.2;   // Максимум SAR (Maximum)

input group "=== Трейлинг ==="
input bool   InpUseClosedBar  = true;  // Брать точку SAR с закрытого бара (без перерисовки)
input int    InpOffsetPts     = 0;     // Отступ стопа от точки SAR, пунктов
input int    InpMinDistPts    = 10;    // Минимальное расстояние от цены, пунктов
input ulong  InpMagic         = 0;     // Magic (0 = любая позиция на символе)

//--- глобальные переменные
int      g_sarHandle   = INVALID_HANDLE;
datetime g_lastBarTime = 0;
double   g_lastSar     = 0;          // последняя известная точка SAR

//+------------------------------------------------------------------+
int OnInit()
  {
   g_sarHandle = iSAR(_Symbol, _Period, InpSarStep, InpSarMax);
   if(g_sarHandle == INVALID_HANDLE)
     {
      Print("Не удалось создать хэндл Parabolic SAR, ошибка ", GetLastError());
      return(INIT_FAILED);
     }
   trade.SetExpertMagicNumber(InpMagic);
   return(INIT_SUCCEEDED);
  }
//+------------------------------------------------------------------+
void OnDeinit(const int reason)
  {
   if(g_sarHandle != INVALID_HANDLE)
      IndicatorRelease(g_sarHandle);
  }
//+------------------------------------------------------------------+
void OnTick()
  {
   //--- работаем раз в бар: новая точка SAR рождается на новом баре
   datetime barTime = iTime(_Symbol, _Period, 0);
   if(barTime == g_lastBarTime && !IsFirstRun())
      return;
   g_lastBarTime = barTime;

   //--- читаем значение SAR
   int shift = InpUseClosedBar ? 1 : 0;
   double sar[2];
   if(CopyBuffer(g_sarHandle, 0, shift, 1, sar) != 1)
     {
      Print("Ошибка чтения буфера SAR, код ", GetLastError());
      return;
     }
   double sarValue = NormalizeDouble(sar[0], _Digits);

   //--- новая точка? если значение не изменилось — переносить нечего
   if(!IsFirstRun() && sarValue == g_lastSar)
      return;
   g_lastSar = sarValue;

   TrailPosition(sarValue);
  }
//+------------------------------------------------------------------+
bool IsFirstRun()
  {
   return(g_lastBarTime == 0);
  }
//+------------------------------------------------------------------+
//| Перенос стоп-лосса за точку SAR                                  |
//+------------------------------------------------------------------+
void TrailPosition(double sar)
  {
   //--- ищем одну позицию по текущему символу
   for(int i = PositionsTotal() - 1; i >= 0; i--)
     {
      ulong ticket = PositionGetTicket(i);
      if(ticket == 0) continue;
      if(PositionGetString(POSITION_SYMBOL) != _Symbol) continue;
      if(InpMagic > 0 && PositionGetInteger(POSITION_MAGIC) != (long)InpMagic) continue;

      long   type     = PositionGetInteger(POSITION_TYPE);
      double curSL    = PositionGetDouble(POSITION_SL);
      double point    = _Point;
      int    digits   = _Digits;
      double minDist  = SymbolInfoInteger(_Symbol, SYMBOL_TRADE_STOPS_LEVEL) * point;
      double offset   = InpOffsetPts * point;
      double bid      = SymbolInfoDouble(_Symbol, SYMBOL_BID);
      double ask      = SymbolInfoDouble(_Symbol, SYMBOL_ASK);

      if(type == POSITION_TYPE_BUY)
        {
         //--- SAR под ценой => переносим стоп ВВЕРХ, только если новый выше старого
         double newSL = NormalizeDouble(sar - offset, digits);
         if(sar >= bid)                       return;   // SAR развернулся — трейлить нечем
         if(newSL <= curSL && curSL > 0)      return;   // двигаем только вверх
         if(bid - newSL < minDist)            return;   // слишком близко к цене

         if(trade.PositionModify(ticket, newSL, PositionGetDouble(POSITION_TP)))
            Print("BUY #", ticket, ": SL перенесён на ", DoubleToString(newSL, digits));
         else
            Print("BUY #", ticket, ": ошибка модификации ", trade.ResultRetcodeDescription());
        }
      else if(type == POSITION_TYPE_SELL)
        {
         //--- SAR над ценой => переносим стоп ВНИЗ, только если новый ниже старого
         double newSL = NormalizeDouble(sar + offset, digits);
         if(sar <= ask)                       return;
         if(curSL > 0 && newSL >= curSL)      return;   // двигаем только вниз
         if(newSL - ask < minDist)            return;

         if(trade.PositionModify(ticket, newSL, PositionGetDouble(POSITION_TP)))
            Print("SELL #", ticket, ": SL перенесён на ", DoubleToString(newSL, digits));
         else
            Print("SELL #", ticket, ": ошибка модификации ", trade.ResultRetcodeDescription());
        }
      return;   // позиция одна — дальше не ищем
     }
  }
//+------------------------------------------------------------------+
