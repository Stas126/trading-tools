//+------------------------------------------------------------------+
//|                                              NewsStopOrders.mq5  |
//|  Отложенные ордера за N минут до важных экономических новостей   |
//+------------------------------------------------------------------+
#property copyright   "Stas126"
#property version     "1.00"
#property description "Buy Stop выше и Sell Stop ниже цены перед важной новостью"

#include <Trade\Trade.mqh>
CTrade trade;

//--- настройки новостей
input group "=== Новости ==="
input int    InpMinutesBefore        = 1;     // За сколько минут до новости выставлять ордера
input bool   InpHighOnly             = true;   // Только высокая важность (false = High + Medium)
input bool   InpSymbolCurrenciesOnly = true;   // Только новости по валютам текущего символа
input int    InpExpiryAfterNewsMin   = 30;     // Удалить неисполненные ордера через N мин после новости (0 = не удалять)
input bool   InpOCO                  = true;   // Отменять второй ордер после срабатывания первого (OCO)

//--- ордер Buy Stop
input group "=== Ордер Buy Stop ==="
input double InpBuyLot      = 0.01;   // Лот
input double InpBuyDistPts  = 20;     // Расстояние от текущей цены, пунктов
input double InpBuySLPts    = 50;     // Стоп-лосс, пунктов (0 = без стопа)
input double InpBuyTPPts    = 100;    // Тейк-профит, пунктов (0 = без тейка)

//--- ордер Sell Stop
input group "=== Ордер Sell Stop ==="
input double InpSellLot     = 0.01;   // Лот
input double InpSellDistPts = 20;     // Расстояние от текущей цены, пунктов
input double InpSellSLPts   = 50;     // Стоп-лосс, пунктов (0 = без стопа)
input double InpSellTPPts   = 100;    // Тейк-профит, пунктов (0 = без тейка)

//--- прочее
input group "=== Прочее ==="
input ulong  InpMagic       = 123456; // Magic number
input int    InpSlippagePts = 10;     // Проскальзывание, пунктов

//--- структура новости
struct NewsEvent
  {
   datetime time;         // время выхода новости (серверное время)
   ulong    event_id;     // id события в календаре
   string   name;         // название события
   ulong    buy_ticket;   // тикет Buy Stop
   ulong    sell_ticket;  // тикет Sell Stop
   bool     done;         // ордера уже выставлены (или попытка сделана)
  };

NewsEvent g_news[];
datetime  g_loaded_day = 0;

//+------------------------------------------------------------------+
int OnInit()
  {
   trade.SetExpertMagicNumber(InpMagic);
   trade.SetDeviationInPoints(InpSlippagePts);
   EventSetTimer(10);           // проверка каждые 10 секунд
   ReloadNews();
   return(INIT_SUCCEEDED);
  }
//+------------------------------------------------------------------+
void OnDeinit(const int reason)
  {
   EventKillTimer();
  }
//+------------------------------------------------------------------+
void OnTick()  { Process(); }
void OnTimer() { Process(); }
//+------------------------------------------------------------------+
void Process()
  {
   CheckNewDay();
   TradeOnNews();
   CleanupOrders();
   HandleOCO();
  }
//+------------------------------------------------------------------+
//| Перезагрузка календаря при смене дня                             |
//+------------------------------------------------------------------+
void CheckNewDay()
  {
   MqlDateTime dt;
   TimeToStruct(TimeCurrent(), dt);
   dt.hour = 0; dt.min = 0; dt.sec = 0;
   datetime day = StructToTime(dt);
   if(day != g_loaded_day)
      ReloadNews();
  }
//+------------------------------------------------------------------+
//| Загрузка важных новостей на текущий день                         |
//+------------------------------------------------------------------+
void ReloadNews()
  {
   MqlDateTime dt;
   TimeToStruct(TimeCurrent(), dt);
   dt.hour = 0; dt.min = 0; dt.sec = 0;
   datetime day_start = StructToTime(dt);
   g_loaded_day = day_start;
   datetime day_end = day_start + 86400 - 1;

   ArrayResize(g_news, 0);

   MqlCalendarValue values[];
   if(!CalendarValueHistory(values, day_start, day_end))
     {
      Print("Ошибка CalendarValueHistory, код ", GetLastError(),
            ". Проверьте, что в терминале включён календарь новостей.");
      return;
     }

   string base  = SymbolInfoString(_Symbol, SYMBOL_CURRENCY_BASE);
   string quote = SymbolInfoString(_Symbol, SYMBOL_CURRENCY_PROFIT);

   for(int i = 0; i < ArraySize(values); i++)
     {
      MqlCalendarEvent ev;
      if(!CalendarEventById(values[i].event_id, ev))
         continue;

      //--- фильтр по важности
      if(InpHighOnly)
        {
         if(ev.importance != CALENDAR_IMPORTANCE_HIGH) continue;
        }
      else
        {
         if(ev.importance < CALENDAR_IMPORTANCE_MODERATE) continue;
        }

      //--- фильтр по валютам символа
      if(InpSymbolCurrenciesOnly)
        {
         MqlCalendarCountry country;
         if(!CalendarCountryById(ev.country_id, country)) continue;
         if(country.currency != base && country.currency != quote) continue;
        }

      int n = ArraySize(g_news);
      ArrayResize(g_news, n + 1);
      g_news[n].time        = values[i].time;
      g_news[n].event_id    = ev.id;
      g_news[n].name        = ev.name;
      g_news[n].buy_ticket  = 0;
      g_news[n].sell_ticket = 0;
      g_news[n].done        = false;

      PrintFormat("Новость на сегодня: %s, время %s",
                  ev.name, TimeToString(values[i].time, TIME_DATE | TIME_MINUTES));
     }

   if(ArraySize(g_news) == 0)
      Print("Важных новостей на сегодня не найдено.");
  }
//+------------------------------------------------------------------+
//| Выставление ордеров в окне перед новостью                        |
//+------------------------------------------------------------------+
void TradeOnNews()
  {
   datetime now = TimeCurrent();

   for(int i = 0; i < ArraySize(g_news); i++)
     {
      if(g_news[i].done) continue;

      datetime start = g_news[i].time - (datetime)(InpMinutesBefore * 60);
      if(now >= start && now < g_news[i].time)
        {
         if(HasOrdersForEvent(g_news[i].event_id))   // защита от повторов после перезапуска
           {
            g_news[i].done = true;
            continue;
           }
         PlaceOrders(g_news[i]);
        }
     }
  }
//+------------------------------------------------------------------+
//| Есть ли уже отложки по этой новости                              |
//+------------------------------------------------------------------+
bool HasOrdersForEvent(ulong ev_id)
  {
   string key = "NW:" + (string)ev_id;
   for(int i = 0; i < OrdersTotal(); i++)
     {
      ulong ticket = OrderGetTicket(i);
      if(ticket == 0) continue;
      if(OrderGetInteger(ORDER_MAGIC) != (long)InpMagic) continue;
      if(OrderGetString(ORDER_SYMBOL) != _Symbol) continue;
      if(StringFind(OrderGetString(ORDER_COMMENT), key) == 0) return true;
     }
   return false;
  }
//+------------------------------------------------------------------+
//| Выставление пары отложенных ордеров                              |
//+------------------------------------------------------------------+
void PlaceOrders(NewsEvent &ev)
  {
   ev.done = true;   // делаем ровно одну попытку, чтобы не спамить дубликатами

   double point  = SymbolInfoDouble(_Symbol, SYMBOL_POINT);
   int    digits = (int)SymbolInfoInteger(_Symbol, SYMBOL_DIGITS);
   double ask    = SymbolInfoDouble(_Symbol, SYMBOL_ASK);
   double bid    = SymbolInfoDouble(_Symbol, SYMBOL_BID);
   double min_dist = SymbolInfoInteger(_Symbol, SYMBOL_TRADE_STOPS_LEVEL) * point;

   //--- цены ордеров
   double buy_price  = NormalizeDouble(ask + InpBuyDistPts  * point, digits);
   double sell_price = NormalizeDouble(bid - InpSellDistPts * point, digits);

   //--- корректировка под минимально допустимое расстояние брокера
   if(buy_price - ask < min_dist)   buy_price  = NormalizeDouble(ask + min_dist, digits);
   if(bid - sell_price < min_dist)  sell_price = NormalizeDouble(bid - min_dist, digits);

   //--- стопы и тейки
   double buy_sl   = (InpBuySLPts  > 0) ? NormalizeDouble(buy_price  - InpBuySLPts  * point, digits) : 0;
   double buy_tp   = (InpBuyTPPts  > 0) ? NormalizeDouble(buy_price  + InpBuyTPPts  * point, digits) : 0;
   double sell_sl  = (InpSellSLPts > 0) ? NormalizeDouble(sell_price + InpSellSLPts * point, digits) : 0;
   double sell_tp  = (InpSellTPPts > 0) ? NormalizeDouble(sell_price - InpSellTPPts * point, digits) : 0;

   //--- срок действия отложек (если брокер поддерживает)
   ENUM_ORDER_TYPE_TIME ttime = ORDER_TIME_GTC;
   datetime expiration = 0;
   if(InpExpiryAfterNewsMin > 0)
     {
      long exp_mode = SymbolInfoInteger(_Symbol, SYMBOL_EXPIRATION_MODE);
      if((exp_mode & SYMBOL_EXPIRATION_SPECIFIED) != 0)
        {
         ttime = ORDER_TIME_SPECIFIED;
         expiration = ev.time + (datetime)(InpExpiryAfterNewsMin * 60);
        }
     }

   string comment = "NW:" + (string)ev.event_id;

   //--- Buy Stop
   if(InpBuyLot > 0)
     {
      if(trade.BuyStop(InpBuyLot, buy_price, _Symbol, buy_sl, buy_tp, ttime, expiration, comment))
        {
         ev.buy_ticket = trade.ResultOrder();
         PrintFormat("Buy Stop #%I64u по цене %s (новость %s)",
                     ev.buy_ticket, DoubleToString(buy_price, digits), ev.name);
        }
      else
         PrintFormat("Buy Stop не выставлен: %s (код %d)",
                     trade.ResultRetcodeDescription(), trade.ResultRetcode());
     }

   //--- Sell Stop
   if(InpSellLot > 0)
     {
      if(trade.SellStop(InpSellLot, sell_price, _Symbol, sell_sl, sell_tp, ttime, expiration, comment))
        {
         ev.sell_ticket = trade.ResultOrder();
         PrintFormat("Sell Stop #%I64u по цене %s (новость %s)",
                     ev.sell_ticket, DoubleToString(sell_price, digits), ev.name);
        }
      else
         PrintFormat("Sell Stop не выставлен: %s (код %d)",
                     trade.ResultRetcodeDescription(), trade.ResultRetcode());
     }
  }
//+------------------------------------------------------------------+
//| Удаление неисполненных отложек после новости                     |
//+------------------------------------------------------------------+
void CleanupOrders()
  {
   if(InpExpiryAfterNewsMin <= 0) return;
   datetime now = TimeCurrent();

   for(int i = OrdersTotal() - 1; i >= 0; i--)
     {
      ulong ticket = OrderGetTicket(i);
      if(ticket == 0) continue;
      if(OrderGetInteger(ORDER_MAGIC) != (long)InpMagic) continue;
      if(OrderGetString(ORDER_SYMBOL) != _Symbol) continue;

      string comment = OrderGetString(ORDER_COMMENT);
      if(StringFind(comment, "NW:") != 0) continue;

      ulong ev_id = (ulong)StringToInteger(StringSubstr(comment, 3));
      for(int j = 0; j < ArraySize(g_news); j++)
        {
         if(g_news[j].event_id == ev_id && now >= g_news[j].time + (datetime)(InpExpiryAfterNewsMin * 60))
           {
            if(trade.OrderDelete(ticket))
               Print("Отложка #", ticket, " удалена после новости ", g_news[j].name);
            break;
           }
        }
     }
  }
//+------------------------------------------------------------------+
//| OCO: после срабатывания одного ордера убираем второй             |
//+------------------------------------------------------------------+
void HandleOCO()
  {
   if(!InpOCO) return;

   for(int i = PositionsTotal() - 1; i >= 0; i--)
     {
      ulong ticket = PositionGetTicket(i);
      if(ticket == 0) continue;
      if(PositionGetInteger(POSITION_MAGIC) != (long)InpMagic) continue;
      if(PositionGetString(POSITION_SYMBOL) != _Symbol) continue;

      string pos_comment = PositionGetString(POSITION_COMMENT);
      if(StringFind(pos_comment, "NW:") != 0) continue;

      //--- позиция по новости открыта: снимаем её оставшиеся отложки
      for(int j = OrdersTotal() - 1; j >= 0; j--)
        {
         ulong ot = OrderGetTicket(j);
         if(ot == 0) continue;
         if(OrderGetInteger(ORDER_MAGIC) != (long)InpMagic) continue;
         if(OrderGetString(ORDER_SYMBOL) != _Symbol) continue;
         if(StringFind(OrderGetString(ORDER_COMMENT), pos_comment) == 0)
           {
            trade.OrderDelete(ot);
            Print("OCO: отложка #", ot, " снята после срабатывания пары.");
           }
        }
     }
  }
//+------------------------------------------------------------------+
